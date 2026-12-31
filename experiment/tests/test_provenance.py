"""A real read-only snapshot plus isolated in-memory alterations. No Spark jobs."""
import pytest

from benchmarks.generate import manifest
from dashboard.views import load
from tuner.common import DATA, RESULTS, ROOT, read
from tuner.ledger import Halt
from tuner.provenance import check_design, check_model_inputs, check_fgcs


def test_throttling_does_not_impute_missing_counters():
    from tuner.thermal import throttle_delta_ms
    a, b = {"package_throttle_ms": 12}, {"package_throttle_ms": 24}
    assert throttle_delta_ms(a,b) == 12
    assert throttle_delta_ms(a,a) == 0
    assert throttle_delta_ms(b,a) is None
    assert throttle_delta_ms({},a) is None
    assert throttle_delta_ms(a,{}) is None


def timing_rows():
    if not (DATA / "manifest.json").is_file():
        pytest.skip("requires the local inputs")
    rows = [r for r in load()[0] if r["phase"] in ("runtime-training", "runtime-validation")]
    if len(rows) < 2:
        pytest.skip("requires a timing collection")
    return rows


def test_cannot_change_assignment_or_confuse_measured_study():
    rows = timing_rows()
    m = manifest()
    summary = check_design(rows, m, True)
    assert summary["planned"] == 315
    assert summary["completed"] == sum(r["status"] != "pending" for r in rows)
    assert check_design(rows, m, False) is None
    assert summary["remaining"] == 315-len(rows)
    with pytest.raises(Halt,match="schedule order"):
        check_design([rows[1],rows[0],*rows[2:]],m,True)
    prefix = check_design(rows[:1],m,True)
    if rows[0]["status"]!="pending":
        assert prefix["next_slot"] == dict(template=rows[1]["template"], phase=rows[1]["phase"],
                                            round=rows[1]["attempt"], config=rows[1]["config"])
    assert check_design([{**rows[0],"status":"pending"}],m,True)["next_slot"] is None
    with pytest.raises(Halt, match="offline attempts closed"):
        check_design(rows[:1], m, True, require_complete=True)
    for altered in ({"config": [1, 1, 1, 9999, False]}, {"seed": 1}, {"energy_required": True},
                    {"attempt": 2}, {"template": "tpch-09"}, {"split_id": "changed"}):
        with pytest.raises(Halt):
            check_design([{**rows[0], **altered}], m, True)
    with pytest.raises(Halt):
        check_design([rows[0], rows[0]], m, True)


def test_model_rejects_changed_source_and_phase():
    parent = RESULTS / "models/runtime"
    if not (parent / "latest.json").is_file():
        pytest.skip("requires a timing checkpoint")
    rows = timing_rows()
    folder = parent / read(parent / "latest.json")["id"]
    info = check_model_inputs(rows, manifest(), folder, True)
    assert info["labels"] == ["runtime_s"]
    with pytest.raises(Halt):
        check_model_inputs(rows, manifest(), folder, False)
    with pytest.raises(Halt):
        check_model_inputs([{**r,"run_id":"changed"} for r in rows],manifest(),folder,True)


def test_actual_fgcs_proposals_and_disallowed_history():
    rows = load()[0]
    proposals = [r for r in rows if r["method"] == "fgcs" and r["attempt"] > 1]
    if not proposals:
        pytest.skip("requires a local FGCS session")
    row = proposals[-1]
    prior = [r for r in rows if r["session"]==row["session"] and r["attempt"] < row["attempt"]]
    source = read(ROOT / row["decision"]["evidence"] / "inputs.json")["source"][0]["_id"]
    by_id = {r["run_id"]:r for r in rows}
    check_fgcs(row,prior,by_id)
    for change in ({"template":row["template"]},{"split":"test"},{"phase":"validation"},{"runtime_s":1e6}):
        with pytest.raises(Halt):
            check_fgcs(row, prior, {**by_id, source:{**by_id[source], **change}})
