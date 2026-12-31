"""Tests for public-data review and the separate timing replication."""
from collections import Counter
import shlex

import pytest

from scripts.query_plan import lookup
from tuner.common import ROOT, read
from tuner.recommendation import submission_flags
from tuner.replicate import schedule, SEEDS, FIXED
from tuner.resources import Config


def test_schedule_is_blocked_and_has_no_duplicated_applications():
    version = read(ROOT.parent / "results/model/metrics.json")["version"]
    jobs = list(schedule(version))
    assert jobs == list(schedule(version))
    assert len(jobs) == len({(j["block"], j["template"], tuple(j["config"])) for j in jobs}) == 90
    expected = {(n, role) for n in read(ROOT / "config/splits.json")["test"]
                for role in ("selected", "fixed", "default", "fgcs_off", "selected_off")}
    for seed in SEEDS:
        runs = [j for j in jobs if j["order_seed"] == seed]
        assert Counter((j["template"], r) for j in runs for r in j["roles"]) == Counter(expected)
        for job in runs:
            c = Config(*job["config"])
            assert not c.rejection()
            if "fixed" in job["roles"]:
                assert c == FIXED
            if any(role.endswith("_off") for role in job["roles"]):
                assert not c.a


def test_flags_are_copyable_and_include_actual_resource_limits():
    c = Config(2, 2, 1, 32, False)
    tokens = shlex.split(submission_flags(list(c)))
    assert "spark://127.0.0.1:17077" in tokens
    assert "spark.dynamicAllocation.enabled=false" in tokens
    assert all(f"{k}={v}" in tokens for k, v in c.settings().items())
    with pytest.raises(ValueError):
        submission_flags([2, 3, 1, 64, True])


def test_file_planning_requires_unambiguous_local_tables():
    m = {"sources": {"x": {"tables": {"Items": {}, "common": {}}},
                     "y": {"tables": {"common": {}}}}}
    assert lookup(m, {"items"}) == {"Items": {}}
    for bad in (set(), {"outside"}, {"common"}):
        with pytest.raises(ValueError):
            lookup(m, bad)


def test_sample_dashboard_uses_published_data():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "dashboard/sample.py"), default_timeout=30).run()
    assert not app.exception
    assert "Q62" in app.title[0].value
    assert app.metric[0].value == "8.033"
    app.selectbox[0].select("tpch-18").run()
    assert not app.exception
    assert app.metric[0].value == "12.646"
    app.selectbox[1].select("default").run()
    assert not app.exception
    assert app.metric[0].delta == "+0.00%"
