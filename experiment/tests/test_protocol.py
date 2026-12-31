"""Synthetic controls and readings are confined to pytest's private temporary directory."""
from pathlib import Path

import pytest

from tuner import ledger, online
from tuner.common import CFG, key, read, save, digest, utc
from tuner.ledger import Ledger, Halt
from tuner.metrics import valid, summarize_session
from tuner.optimizer import diverse, choose
from tuner.resources import Config, feasible, cost


def test_recover_before_decision_copy_and_after_outcome_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RESULTS", tmp_path)
    db = Ledger(tmp_path/"example.sqlite")
    sid = db.session("development", "example", "random", CFG["seed"], {"limits": CFG["limits"]}, 2)
    first = db.reserve(sid, feasible()[0], {})
    db.recover()
    path = tmp_path/"raw"/first["run_id"]
    assert read(path/"decision.json") == first
    assert read(path/"outcome.json")["estimated_charge"]
    assert db.rows(sid)[0]["status"] == "aborted"
    assert db.rows(sid)[0]["cost_usd"] == first["reserved_usd"]
    second = db.reserve(sid, feasible()[1], {})
    path = tmp_path/"raw"/second["run_id"]
    outcome = {"status": "failed", "cost_usd": 0.00001}
    save(path/"outcome.json", outcome)
    db.recover()
    db.recover()
    assert db.rows(sid)[1] == {**second, **outcome}
    assert len(db.rows(sid)) == 2
    with pytest.raises(Halt):
        db.reserve(sid, feasible()[2], {})


def test_reservation_tamper_and_nonfinite_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "RESULTS", tmp_path)
    path = tmp_path/"example.sqlite"
    db = Ledger(path)
    sid = db.session("development", "example", "random", CFG["seed"], {"limits": CFG["limits"]})
    first = db.reserve(sid, feasible()[0], {})
    for charge in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            db.finish(first["run_id"], {"status": "failed", "cost_usd": charge})
    with pytest.raises(Halt):
        db.finish(first["run_id"], {"status": "ok", "cost_usd": 0, "config": []})
    copy = tmp_path/"raw"/first["run_id"]/"decision.json"
    save(copy, {**first, "attempt": 9})
    with pytest.raises(Halt, match="differs"):
        db.recover()
    assert db.rows()[0]["status"]=="pending"


def test_frozen_initial_pool_cannot_expand_during_warm_start():
    choices=feasible(4.0)
    expanded=feasible(9.)
    pred={"predictions":[dict(config=list(c),front=True,distance=.1,predicted=[1.,.001,1.])
                         for c in choices[1:]]}
    c,decision=diverse(expanded[1:],[choices[0]],pred)
    assert c in choices[1:]
    with pytest.raises(ValueError):
        diverse([c for c in expanded if c not in choices],[choices[0]],pred)


def test_online_rejects_timing_only_and_cross_split(tmp_path):
    db=Ledger(tmp_path/"example.sqlite")
    m={"workloads":{"secret":{"split":"test"},"known":{"split":"train"}}}
    with pytest.raises(Halt,match="Measured"):
        online.session(db,m,"example","test","secret","random",CFG["seed"],False)
    with pytest.raises(Halt,match="unseen"):
        online.session(db,m,"example","test","known","random",CFG["seed"],True)
    with pytest.raises(Halt,match="Three-objective"):
        online.session(db,m,"example","development","known","full",CFG["seed"],False)
    assert db.rows()==[]


def test_multiobjective_loop_in_tmp_directory(tmp_path,monkeypatch):
    """Run the actual acquisition over seven steps, with fixture I/O only. No live SQL or device."""
    import tuner.model as model
    work = tmp_path/"results"
    work.mkdir()
    monkeypatch.setattr(online,"ROOT",tmp_path)
    monkeypatch.setattr(online,"RESULTS",work)
    monkeypatch.setattr(online,"Package",lambda: type("Fixture",(),{"sample":lambda self: None})())
    monkeypatch.setattr(online,"wait_for_headroom",lambda need,**kwargs:{"available_gib":5.0})
    monkeypatch.setattr(online,"available_gib",lambda:5.0)
    # Reduce Monte Carlo work under pytest. The discrete acquisition implementation is unchanged.
    monkeypatch.setitem(CFG,"online",{**CFG["online"],"samples":16,"gp_maxiter":8,"scoring_batch":12})
    m={"workloads":{"example":{"split":"test"}},"version":"fixture","split_id":"fixture"}
    folder=tmp_path/"model"
    folder.mkdir()
    (folder/"model.pt").write_bytes(b"fixture-only")
    def mock_recommend(folder,m,name,pool,**kwargs):
        assert all(c.required_gib()<=5. for c in pool)
        return dict(runtime_only=False,version="fixture",template=name,split_id="fixture",
                    initial=list(pool[0]),predicted=[10,.0002,100],decision_time=utc(),
                    rule="fixture first",checkpoint_sha256=digest(folder/"model.pt"),
                    predictions=[dict(config=list(c),predicted=[10,.0002,100],distance=.1,front=True)
                                 for c in pool])
    monkeypatch.setattr(model,"recommend",mock_recommend)
    def fixture_submit(store,sid,c,m,reason,required):
        assert required
        row=store.reserve(sid,c,dict(decision=reason))
        assert (tmp_path/reason["pre_run_forecast"]).is_file()
        i=row["attempt"]
        t=12.+(i%3)+0.4*i
        outcome=dict(status="ok",output_ok=True,runtime_s=t,cost_usd=cost(c,t),energy_j=180.-4*i,
                     domain="package-0",violations=[])
        store.finish(row["run_id"],outcome)
        return {**row,**outcome}
    monkeypatch.setattr(online,"submit",fixture_submit)
    def run():
        db=Ledger(work/"fixture.sqlite")
        summary=online.session(db,m,"fixture","test","example","full",CFG["seed"],True,folder)
        return summary,db.rows()
    first,rows=run()
    second,duplicate=run()
    assert first==second and rows==duplicate
    assert len(rows)==10 and first["valid_count"]==10
    assert len({tuple(r["config"]) for r in rows})==10
    assert all(valid(r) for r in rows)
    assert [r["decision"]["reason"] for r in rows[3:]]==["qLogNEHVI"]*7
    for i in range(3,10):
        assert rows[i]["decision"]["observations"]==[r["run_id"] for r in rows[:i]]
    assert first["measured_front"] and set(first["choices"].values())<=set(first["measured_front"])
    curve=summarize_session(rows)
    assert all(b["hypervolume"]>=a["hypervolume"]-1e-12 for a,b in zip(curve,curve[1:]))
    assert curve[-1]["cumulative_cost_usd"]<=CFG["limits"]["session_usd"]
    with pytest.raises(ValueError,match="exhausted"):
        choose("full",feasible(),rows,CFG["seed"],CFG["limits"],.01)
