"""Read-only checks of real artifacts. These do not submit Spark jobs."""
import json
from pathlib import Path
import pytest
from tuner.common import CFG, RESULTS, ROOT, DATA, read
from tuner.metrics import summarize_evaluation
from tuner.plan import read_plan,directory,validate_graph

HAS_DATA=(DATA/"manifest.json").is_file()
HAS_LEDGER=(RESULTS/"runs.sqlite").is_file()


@pytest.mark.skipif(not HAS_DATA,reason="generate real benchmark inputs first")
def test_real_graph_evidence():
    from benchmarks.generate import manifest
    m=manifest()
    if not (directory(m["version"],"tpch-03")/"meta.json").is_file():
        pytest.skip("capture real Spark plans first")
    ops=set()
    for name in m["workloads"]:
        meta,g=read_plan(m,name)
        validate_graph(g)
        assert meta["job_ids"]==[] and meta["operators"]>0
        for node in g["nodes"]:
            assert set(node)=={"depth","op","join","rows","bytes"}
            ops.add(node["op"])
    assert {"ShuffleExchange","FileSourceScan","HashAggregate"} <= ops
    assert "SortMergeJoin" in ops or "BroadcastHashJoin" in ops


@pytest.mark.skipif(not HAS_LEDGER,reason="requires the real pilot")
def test_actual_execution_and_descriptor():
    from dashboard.views import load
    from tuner.events import audit
    from baselines.fgcs.bridge import describe
    rows,_,_=load()
    pilots=[r for r in rows if r["phase"]=="pilot" and r["status"]=="ok"]
    if not pilots:
        pytest.skip("pilot not run")
    assert {r["family"] for r in pilots}=={"tpch","tpcds","hibench"}
    for r in pilots:
        details=audit(RESULTS/"raw"/r["run_id"])
        assert details["tasks"]>0
        assert details["rows"]==r["rows"]
        assert len(details["actual"]["executors"])==r["config"][0]
        if not r["config"][-1]:
            desc=describe(r)
            assert len(desc["vector_metrics_garralda"])==100
            assert desc["dataset_size"]>0 and desc["time_execution"]==r["runtime_s"]


@pytest.mark.skipif(not (ROOT/"evidence/m4/historical.log").exists(),reason="run the original historical entry point")
def test_published_runner():
    import subprocess,sys
    subprocess.run([sys.executable,"baselines/fgcs/verify.py"],check=True)
    assert "PROPOSAL_ONLY" in (ROOT/"evidence/m4/proposal.log").read_text()


@pytest.mark.skipif(not (HAS_LEDGER and HAS_DATA),reason="requires the running study")
def test_dashboard_switches_without_submission():
    from streamlit.testing.v1 import AppTest
    from dashboard.views import load
    def control(label):
        return next(s for s in page.selectbox if s.label==label)
    before=[r["run_id"] for r in load()[0] if r["phase"]=="test"]
    page=AppTest.from_file(str(ROOT/"dashboard/app.py"),default_timeout=40).run()
    assert not page.exception
    assert len(page.tabs)==5
    assert len(page.get("graphviz_chart"))==1
    assert "Download graph" in [d.label for d in page.get("download_button")]
    if any(s.label=="Inspect attempt" for s in page.selectbox):
        assert any(p.label=="Session CSV" for p in page.get("download_button"))
        t=control("Inspect attempt")
        t.select(int(t.options[-1].split()[-1])).run()
        assert not page.exception
    control("Benchmark").select("HiBench").run()
    control("Workload").select("hibench-join").run()
    assert not page.exception and page.title[0].value=="HiBench · Join"
    from benchmarks.generate import manifest
    from tuner.preview import current
    if not before and current("hibench-join", manifest()):
        assert "Download forecast" in [d.label for d in page.get("download_button")]
        assert any("Timing model only" in item.value for item in page.caption)
        assert page.get("plotly_chart")
    page.checkbox[0].uncheck().run()
    assert not page.exception and len(page.get("graphviz_chart"))==1
    control("Benchmark").select("TPC-DS").run()
    assert not page.exception
    assert before==[r["run_id"] for r in load()[0] if r["phase"]=="test"]


def test_regret_gated_until_all_methods_close():
    fixture=[]
    for method in CFG["evaluation"]["methods"]:
        fixture.append(dict(version="fixture",template="example",method=method,phase="test",attempt=1,
                session="example/"+method,seed=1,run_id=method,output_ok=True,status="ok",
                cost_usd=.001,energy_j=120,domain="package-0",runtime_s=10,violations=[]))
    curves,_,_=summarize_evaluation(fixture,set())
    assert all(x["regret"] is None for x in curves)
    curves,summary,front=summarize_evaluation(fixture,{x["session"] for x in fixture})
    assert all(x["regret"]==0 for x in curves)
    assert len(front)==6 and len(summary)==6
    assert all(x["front_size"]==1 for x in summary)
