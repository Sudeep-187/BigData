"""The demonstration has no execution path and accepts no energy estimates."""
from copy import deepcopy

import pytest
from tuner import preview
from tuner.common import ROOT, RESULTS, read
from tuner.resources import feasible, cost


def sample(monkeypatch):
    monkeypatch.setattr(preview, "read_plan", lambda m,n: ({"graph_id":"abc"}, {}))
    pool = feasible(3.75)
    points = [(10., cost(c, 10.)) for c in pool]
    high = max(x for _, x in points)
    low = min(x for _, x in points)
    scores = [dict(config=list(c), predicted=list(p), distance=(p[1]-low)/(high-low),
                   front=p[1]==low) for c,p in zip(pool, points)]
    m = dict(workloads={"example":{"split":"test"}}, version="fixture", split_id="1234")
    item = dict(template="example", runtime_only=True, objectives=["runtime_s","cost_usd"],
                split_id=m["split_id"], version=m["version"], available_gib=3.75, graph_id="abc",
                checkpoint_sha256="fixture", embedding=[0.]*64, predictions=scores,
                initial=scores[0]["config"], predicted=scores[0]["predicted"])
    return item,m


def test_predicted_pool_and_tamper(monkeypatch):
    from dashboard.figures import forecast_chart
    item,m = sample(monkeypatch)
    assert preview.validate_preview(item, "example", m, "fixture") == item
    chart = forecast_chart(item)
    assert sum(len(trace.x) for trace in chart.data) == len(item["predictions"])
    assert len(chart.data[-1].x) == 1
    for change in ({"initial":item["predictions"][1]["config"]},
                   {"predictions":item["predictions"][:-1]},
                   {"checkpoint_sha256":"other"}, {"runtime_only":False},
                   {"objectives":["runtime_s","cost_usd","energy_j"]}):
        with pytest.raises(ValueError):
            preview.validate_preview({**item, **change}, "example", m, "fixture")
    for change in ({"predicted":[10.,1.]}, {"distance":.9}, {"front":False}):
        copy=deepcopy(item)
        copy["predictions"][0].update(change)
        with pytest.raises(ValueError):
            preview.validate_preview(copy,"example",m,"fixture")


def test_saved_forecasts_use_only_pre_action_plans():
    if not (RESULTS / "models/runtime/latest.json").exists():
        pytest.skip("Requires a local timing checkpoint")
    from benchmarks.generate import manifest
    from dashboard.views import load
    m = manifest()
    before = [r["run_id"] for r in load()[0] if r["phase"]=="test"]
    held_out = read(ROOT / "config/splits.json")["test"]
    if not preview.current(held_out[0], m):
        pytest.skip("Requires ./bd08 preview")
    for template in held_out:
        result = preview.current(template,m)
        assert result and result["runtime_only"] and len(result["predicted"]) == 2
        assert "energy_j" not in result["objectives"]
    assert preview.current("tpch-06", m) is None
    assert before == [r["run_id"] for r in load()[0] if r["phase"]=="test"]
