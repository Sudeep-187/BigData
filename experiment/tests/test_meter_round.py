"""Synthetic RAPL traces for tests only. No study file or hardware access."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from tuner import energy, pilot
from tuner.audit import check_meter
from tuner.common import CFG, save
from tuner.ledger import Halt


def sample_trace():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    # Exactly one wrap. All four 250 ms intervals deliver one joule.
    samples = [
        dict(uj=value, mono_ns=i * 250_000_000, time_utc=(start + timedelta(seconds=i / 4)).isoformat())
        for i, value in enumerate((998_000_000, 999_000_000, 0, 1_000_000, 2_000_000))
    ]
    return dict(samples=samples, domain="package-0", energy_j=4., error=None, range_uj=1_000_000_000,
                wraps=1, unit="microjoules", device="/sys/class/powercap/intel-rapl:0/energy_uj",
                sample_interval_s=.25, access="powercap")


def row(name, split="train", family="tpch"):
    samples = sample_trace()["samples"]
    return dict(phase="training" if split == "train" else "validation", attempt=1, energy_required=True,
                version="fixture", split_id="split", template=name, family=family, split=split,
                run_id="fixture-"+name, status="ok", output_ok=True, violations=[], domain="package-0",
                energy_j=4., runtime_s=1., cost_usd=.0002, limits=CFG["limits"],
                start_utc=samples[0]["time_utc"], end_utc=samples[-1]["time_utc"])


def test_trace_reconciliation_and_corrupt_input():
    record = row("a")
    original = sample_trace()
    assert check_meter(record, original) == 5
    for k, value in (("device", "other"), ("access", "estimated"), ("domain", "core"), ("unit", "watts"),
                     ("energy_j", 2), ("wraps", 0), ("sample_interval_s", 1.), ("error", "lost read")):
        with pytest.raises(ValueError):
            check_meter(record, {**original, k: value})
    with pytest.raises(ValueError, match="time-window"):
        check_meter({**record, "runtime_s": 1.25}, original)
    for i in (0, 1, 4):
        wrong = deepcopy(original)
        wrong["samples"][i]["time_utc"] = "2027-01-01T00:00:00+00:00"
        with pytest.raises(ValueError, match="timestamps"):
            check_meter(record, wrong)


@pytest.fixture
def isolated_round(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    monkeypatch.setattr(pilot, "RESULTS", tmp_path/"results")
    items = [row("a"), row("b", family="hibench"), row("c", split="validation", family="tpcds")]
    manifest = dict(version="fixture", split_id="split",
                    workloads={r["template"]: dict(split=r["split"], family=r["family"]) for r in items})
    manifest["workloads"]["secret"] = dict(split="test", family="tpch")
    for record in items:
        save(tmp_path/"results"/"raw"/record["run_id"]/"energy.json", sample_trace())
    return items, manifest


def test_paired_round_is_idempotent_and_excludes_timing_and_test(isolated_round, tmp_path):
    rows, m = isolated_round
    extras = [dict(phase="runtime-training"), dict(phase="test"), dict(phase="training", attempt=2)]
    summary = pilot.record_measured_round(rows + extras, m)
    assert summary["observed_families"] == ["hibench", "tpcds", "tpch"]
    assert summary["first_round_total_j"] == 12
    assert summary["attempts"] == summary["paired_and_correct"] == 3
    assert summary["projected_training_s"] == 2 * CFG["training"]["per_template"]
    path = tmp_path/"evidence/m5/paired-round.json"
    before = path.stat().st_mtime_ns
    assert pilot.record_measured_round(rows, m) == summary
    assert before == path.stat().st_mtime_ns
    with pytest.raises(Halt, match="differs"):
        pilot.record_measured_round([{**rows[0], "cost_usd": .01}, *rows[1:]], m)


def test_paired_round_does_not_impute_missing_measurements(isolated_round):
    rows, m = isolated_round
    bad = {**rows[0], "energy_j": None}
    for change in (bad, {**rows[0], "status": "pending"}, {**rows[0], "split": "test"},
                   {**rows[0], "energy_required": False}, {**rows[0], "version": "other"}):
        with pytest.raises(Halt):
            pilot.record_measured_round([change, *rows[1:]], m)
    for wrong in (rows[:-1], rows + [rows[0]], rows + [row("secret", split="test")]):
        with pytest.raises(Halt):
            pilot.record_measured_round(wrong, m)
    bad.update(status="missing_energy")
    report = pilot.record_measured_round([bad, *rows[1:]], m)
    assert report["first_round_total_j"] is None
    assert report["paired_and_correct"] == 2
    assert report["observations"][0]["samples"] == 0


def test_meter_error_does_not_create_a_value(monkeypatch):
    def denied():
        raise PermissionError("Fixture only")
    monkeypatch.setattr(energy, "Package", denied)
    with pytest.raises(PermissionError):
        energy.Meter(required=True)
    meter = energy.Meter(required=False)
    meter.start()
    _, result = meter.finish()
    assert result["energy_j"] is None and result["error"] == "Fixture only"
