"""No experiment files. These small fixtures exercise descriptive summary rules."""
from copy import deepcopy
import pytest
from report.derive import method_summary,aggregate_steps,describe,winners
from tuner.metrics import summarize_evaluation
from tuner.common import CFG


def examples():
    rows=[]
    for n in ("a","b","c","d"):
        for m in CFG["evaluation"]["methods"]:
            sid=n+m
            r=dict(session=sid,template=n,run_id=sid,attempt=1,phase="test",version="fixture",
                   method=m,seed=42,energy_j=10 if m=="full" else 20,runtime_s=2,cost_usd=.001,
                   status="ok",output_ok=True,violations=[],domain="package-0")
            if n=="b" and m=="default":
                r.update(status="incorrect",output_ok=False)
            if n=="c" and m=="full":
                r.update(status="timeout",output_ok=False,energy_j=None,violations=["timeout","deadline"])
            rows.append(r)
    return summarize_evaluation(rows,{r["session"] for r in rows})[:2]


def test_summary_denominators_safety_and_missing_energy():
    curves,summary=examples()
    block=[r for r in summary if r["method"]=="full"]
    info=method_summary(block)
    assert info["valid_first"]==3 and info["selected_jobs"]==3 and info["violations"]==1
    assert info["first_energy_j_vs_default_pct"]["n"]==2
    assert info["first_energy_j_vs_default_pct"]["lower"]==2
    assert info["first_energy_j_vs_default_pct"]["median"]==-50
    assert info["first_runtime_s_vs_default_pct"]["equal"]==2
    assert info["first_runtime_s"]["n"]==3
    assert info["violation_pct"]==25 and info["measured"]==3 and info["tuning_j"] is None
    assert info["tuning_usd"]==pytest.approx(.004)
    assert describe([None,"",1])["sample_sd"] is None
    stats=list(aggregate_steps(curves))
    assert len(stats)==30 and {s["attempt"] for s in stats}=={1}
    assert next(r for r in stats if r["method"]=="full" and r["metric"]=="hypervolume")["n"]==3


def test_no_misleading_pooling_or_rank_for_incomplete_or_failed_methods():
    rows,summary=examples()
    block=[r for r in summary if r["method"]=="full"]
    for tweak in (dict(template="d"),dict(seed=1),dict(method="other"),dict(reference_closed=False)):
        altered=deepcopy(block)
        altered[0].update(tweak)
        with pytest.raises(ValueError):
            method_summary(altered)
    assert winners({"a":dict(regret=None),"b":dict(regret=None)},"regret")==[]
    assert winners({"a":dict(regret=.01),"b":dict(regret=.01)},"regret")==["a","b"]
    by_name={r["method"]:r for r in summary if r["template"]=="a"}
    assert winners(by_name,"hypervolume")==["full"]
    assert winners(by_name,"regret")==["full"]
    with pytest.raises(ValueError):
        list(aggregate_steps([rows[0],rows[0]]))
