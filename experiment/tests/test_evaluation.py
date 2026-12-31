"""In-memory examples of the evaluation rules. No fixtures are ever saved to an experiment."""
from copy import deepcopy

import pytest
from tuner.common import CFG
from tuner.metrics import summarize_evaluation
from tuner.reporting import paired_summary


def fixture(method, attempt=1, seed=1, value=1., **extra):
    sid = f"fixture-{method}-{seed}"
    t, c, e = CFG["evaluation"]["normalization"]
    observation = dict(session=sid, run_id=f"{sid}-{attempt}", phase="test", version="temporary",
                       method=method, template="example", attempt=attempt, seed=seed,
                       runtime_s=value*t, cost_usd=value*c, energy_j=value*e,
                       status="ok", output_ok=True, violations=[], domain="package-0")
    return {**observation, **extra}


def test_complete_comparison_keeps_search_spend_separate_from_the_selected_run():
    rows=[]
    for method in CFG["evaluation"]["methods"]:
        for i in range(1, 2 if method=="default" else 11):
            value = .5 if method=="default" else (.1 if method=="random" and i==4 else .6)
            rows.append(fixture(method,i,value=value))
    histories,summaries,front=summarize_evaluation(rows,set())
    assert len(histories)==51 and len(summaries)==6
    assert all(r["session_closed"] and r["reference_closed"] for r in summaries)
    random=next(x for x in summaries if x["method"]=="random")
    full=next(x for x in summaries if x["method"]=="full")
    assert random["balanced_attempt"]==4 and random["regret"]==pytest.approx(0.)
    assert random["balanced_cost_usd"]==pytest.approx(.0006)
    assert random["cumulative_cost_usd"]==pytest.approx(.006*(9*.6+.1))
    assert random["balanced_runtime_s_vs_default_pct"]==pytest.approx(-80.)
    assert random["first_energy_j_vs_default_pct"]==pytest.approx(20.)
    assert full["regret"]==pytest.approx(.5)
    assert full["balanced_attempt"]==1
    assert random["hypervolume"]>full["hypervolume"]
    assert [r["attempt"] for r in front if r["method"]=="random"]==[4]
    assert all(x["n"]==1 and x["sample_sd"] is None for x in paired_summary(summaries))


def test_failed_default_and_unusable_trials_do_not_create_an_improvement():
    rows=[fixture(m,value=.2) for m in CFG["evaluation"]["methods"]]
    rows[0].update(status="incorrect",output_ok=False)
    rows[1].update(status="timeout",energy_j=None,violations=["deadline","timeout"])
    rows.append(fixture("random",2,status="missing_energy",energy_j=None))
    stopped={r["session"] for r in rows}
    curves,summary,front=summarize_evaluation(rows,stopped)
    failed=next(s for s in summary if s["method"]=="random")
    assert failed["failures"]==2 and failed["violations"]==1 and failed["violation_pct"]==50
    assert failed["balanced"] is None and failed["hypervolume"] is None and failed["regret"] is None
    assert failed["front_size"]==0 and failed["cumulative_energy_j"] is None
    assert all(r["first_cost_usd_vs_default_pct"] is None for r in summary)
    assert not any(r["method"] in {"default","random"} for r in front)
    assert all(r["regret"] is None for r in curves if r["method"]=="random")


def test_one_pending_attempt_withholds_regret_for_only_its_own_seed():
    rows=[fixture(m,seed=s,value=s*.1) for m in CFG["evaluation"]["methods"] for s in (1,2)]
    sessions={r["session"] for r in rows}
    rows[-1]["status"]="pending"
    curves,summaries,_=summarize_evaluation(rows,sessions)
    assert all(x["regret"] is None and not x["reference_closed"] for x in summaries if x["seed"]==2)
    assert all(x["pooled_best"]==pytest.approx(.1) for x in summaries if x["seed"]==1)
    rows[-1]["status"]="ok"
    _,closed,_=summarize_evaluation(rows,sessions)
    assert all(x["pooled_best"]==pytest.approx(.2) for x in closed if x["seed"]==2)
    aggregate=next(x for x in paired_summary(closed)
                   if x["method"]=="full" and x["metric"]=="first_runtime_s")
    assert aggregate["n"]==2 and aggregate["mean"]==pytest.approx(13.5)
    assert aggregate["sample_sd"]==pytest.approx(9/2**.5)


def test_extra_trial_or_unknown_method_cannot_lower_the_reference_score():
    for rows in ([fixture("default"),fixture("default",2)],
                 [fixture("full",i) for i in range(1,12)], [fixture("undeclared")]):
        with pytest.raises(ValueError):
            summarize_evaluation(rows,set())


def test_results_note_only_names_winners_when_an_entire_block_has_closed():
    from tuner.results_note import study_note
    summary = dict(config=CFG, created="fixture", version="fixture", split_id="fixture",
                   counts=dict(closed=0,pending=0,measured=0,measured_tests=0,incorrect=0,failures=0,tests=0),
                   comparisons=[], phase={}, models={}, capacity=None, development=[],
                   graphs=[dict(template="example",split="test")])
    note=study_note(summary,[],[])
    assert "No held-out result is available" in note and "Highest final" not in note
    rows=[fixture(m,seed=CFG["seed"],value=.1 if m=="random" else .3) for m in CFG["evaluation"]["methods"]]
    summary["counts"].update(closed=6,measured=6,measured_tests=6,tests=6)
    summary["comparisons"]=summarize_evaluation(rows,set())[1]
    assert "Highest final" not in study_note(summary,[],[])
    summary["comparisons"]=summarize_evaluation(rows,{r["session"] for r in rows})[1]
    note=study_note(summary,[],[])
    assert "Highest final hypervolume came from Random search" in note
    assert "Lowest empirical regret came from Random search" in note
    assert "1 of 1 planned" in note
    assert "No held-out result" not in note


def test_results_note_matches_exported_files_when_present():
    from tuner.common import RESULTS, read, digest
    from tuner.results_note import study_note
    tables=RESULTS/"tables"
    if not (tables/"results.md").is_file():
        pytest.skip("requires an export with a results note")
    assert read(tables/"index.json")["note_sha256"]==digest(tables/"results.md")
    assert (tables/"results.md").read_text().startswith("# BD-08 experiment results")
