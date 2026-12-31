"""Synthetic pre-test rankings in an isolated results directory."""
import pytest

from tuner import freeze, online
from tuner.common import digest, key, read, save, utc
from tuner.ledger import Halt
from tuner.resources import cost, feasible


@pytest.fixture
def forecasts(tmp_path, monkeypatch):
    split = {"test": ["sample-a", "sample-b"]}
    save(tmp_path/"config/splits.json", split)
    manifest = dict(version="fixture", split_id=key(split),
                    workloads={n: {"split": "test"} for n in split["test"]})
    (tmp_path/"model.pt").write_bytes(b"fixture")
    monkeypatch.setattr(freeze, "ROOT", tmp_path)
    monkeypatch.setattr(freeze, "RESULTS", tmp_path)
    monkeypatch.setattr(freeze, "CFG", {"seeds": [42]})
    monkeypatch.setattr(freeze, "read_plan", lambda m, n: (dict(graph_id=n, job_ids=[]), {}))
    monkeypatch.setattr(freeze, "wait_for_headroom", lambda need: {"available_gib": need})
    monkeypatch.setattr(freeze, "feasible", lambda *args: feasible(*args)[:2])

    def predict(m, name, folder, pool, sid):
        items = []
        for i, c in enumerate(pool):
            seconds = 1 + i * 10
            items.append(dict(config=list(c), predicted=[seconds, cost(c, seconds), seconds*10],
                              front=i == 0, distance=i * 3**0.5))
        result = dict(template=name, runtime_only=False, version=m["version"],
                      split_id=m["split_id"], graph_id=name, embedding=[0.0]*64,
                      checkpoint_sha256=digest(folder/"model.pt"), inference_s=.1,
                      objectives=["runtime_s", "cost_usd", "energy_j"],
                      decision_time=utc(), rule="predicted ideal", predictions=items, initial=items[0]["config"],
                      predicted=items[0]["predicted"])
        save(folder/"predictions"/(key(sid)+".json"), result, exclusive=True)
        return result

    monkeypatch.setattr(online, "full_prediction", predict)
    return lambda times=(), create=False: freeze.assemble(
        manifest, tmp_path, times, "protocol", create=create)


def test_seal_before_any_method_and_resume(forecasts, tmp_path, monkeypatch):
    proof = forecasts(create=True)
    assert len(proof["forecasts"]) == 2
    monkeypatch.setattr(online, "full_prediction", lambda *args: pytest.fail("regenerated"))
    assert forecasts([utc()], create=True) == proof
    with pytest.raises(Halt, match="postdates"):
        forecasts(["2000-01-01T00:00:00.000000+00:00"])
    next((tmp_path/"predictions").glob("*.json")).unlink()
    with pytest.raises(Halt, match="Missing original"):
        forecasts([utc()], create=True)


def test_no_backfill(forecasts):
    with pytest.raises(Halt, match="missing pre-test"):
        forecasts([utc()], create=True)


@pytest.mark.parametrize("field", ["cost", "rank", "initial", "digest"])
def test_modified_forecast(forecasts, tmp_path, field):
    forecasts(create=True)
    path = next((tmp_path/"predictions").glob("*.json"))
    pred = read(path)
    if field == "cost":
        pred["predictions"][0]["predicted"][1] *= 2
    elif field == "rank":
        pred["predictions"][0]["front"] = False
    elif field == "initial":
        pred["initial"] = pred["predictions"][1]["config"]
    else:
        pred["embedding"][0] = 1
    save(path, pred)
    with pytest.raises(Halt):
        forecasts([utc()])


def test_sealed_first_submission(forecasts, tmp_path, monkeypatch):
    from tuner.ledger import Ledger

    entry = forecasts(create=True)["forecasts"][0]
    name = entry["template"]
    model = tmp_path/"model.pt"
    manifest = dict(version="fixture", split_id=key(read(tmp_path/"config/splits.json")),
                    workloads={name: {"split": "test"}})
    monkeypatch.setattr(online, "ROOT", tmp_path)
    monkeypatch.setattr(online, "RESULTS", tmp_path)
    monkeypatch.setattr(online, "Package", lambda: type("Meter", (), {"sample": lambda self: None})())
    monkeypatch.setattr(online, "wait_for_headroom", lambda *a, **kw: {"available_gib": 10})
    monkeypatch.setattr(online, "available_gib", lambda: 10)
    monkeypatch.setattr(online, "full_prediction", lambda *a: pytest.fail("unexpected inference"))
    monkeypatch.setitem(online.CFG, "seeds", [42])
    db = Ledger(tmp_path/"fixture.sqlite")

    def submit(store, sid, c, m, reason, required):
        assert list(c) == entry["initial"] and required
        assert reason["precomputed_inference_s"] == entry["inference_s"]
        assert reason["overhead_s"] >= entry["inference_s"]
        row = store.reserve(sid, c, dict(decision=reason))
        outcome = dict(status="ok", output_ok=True, runtime_s=1, cost_usd=cost(c, 1),
                       energy_j=10, domain="package-0", violations=[])
        store.finish(row["run_id"], outcome)
        store.stop(sid, "fixture complete")
        return outcome

    monkeypatch.setattr(online, "submit", submit)
    def run():
        return online.session(db, manifest, "protocol", "test", name, "full", 42,
                              True, model.parent, sealed=entry)
    assert run()["attempts"] == 1
    assert run()["attempts"] == 1


def test_offline_review_checks_grid_and_timestamp(forecasts, tmp_path):
    from report.verify_snapshot import check_seal
    proof = forecasts(create=True)
    split = read(tmp_path/"config/splits.json")
    configs = feasible()[:2]
    knobs = {k: list(dict.fromkeys(getattr(c, k) for c in configs)) for k in "ncmpa"}
    cfg = dict(seeds=[42], knobs=knobs, cluster=online.CFG["cluster"])
    summary = dict(config=cfg, version="fixture", models={"measured": {
        "metrics": {"checkpoint_sha256": proof["checkpoint_sha256"]}}})
    audit = {"forecast_sealed_utc": proof["sealed_utc"]}
    protocol = {"config": cfg}
    save(tmp_path/"protocol.json", protocol)
    proof["protocol"] = key(protocol)
    save(tmp_path/"frozen.json", proof)
    row = dict(phase="test", session="test/sample-b/default/42",
               protocol=key(protocol), decision_utc=utc())
    check_seal(tmp_path, summary, split, audit, [row])
    row["decision_utc"] = "1999-01-01T00:00:00.000000+00:00"
    with pytest.raises(ValueError, match="seal"):
        check_seal(tmp_path, summary, split, audit, [row])
