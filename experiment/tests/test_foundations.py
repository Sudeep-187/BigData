"""Unit tests only. Fabricated values stay in test fixtures and temporary folders."""
from copy import deepcopy
import math
import os
import sys
import pytest
from benchmarks.generate import split_map
from tuner.common import CFG, read, ROOT
from tuner.energy import delta_joules, Reading
from tuner.resources import Config, raw, feasible, rate, cost, bounded_seconds
from tuner.ledger import Ledger, Halt
from tuner.runner import run_process
from tuner.plan import validate_graph
from tuner.validation import ordered, compare
from tuner.metrics import dominates, nondominated, pareto, hypervolume, summarize_session, valid, roles


def test_frozen_split():
    groups = read(ROOT/"config/splits.json")
    split = split_map(groups)
    assert [len(groups[k]) for k in ["train","validation","test"]]==[15,3,4]
    assert {k.split("-")[0] for k,g in split.items() if g=="test"}=={"tpch","tpcds","hibench"}
    groups["test"].append(groups["train"][0])
    with pytest.raises(ValueError):
        split_map(groups)


def test_search_space_and_tariff():
    assert len(raw())==576
    assert len(feasible())==180
    for c in feasible():
        assert c.cores<=4 and c.heap<=3
        assert not c.rejection()
    assert Config(3,3,1,8,True).rejection()
    assert Config(1,1,1,8,0).rejection()
    assert Config(2,2,2,8,True).rejection()
    assert not feasible(available=2.1)
    low=Config(1,1,1,8,False)
    assert cost(low,3600)==pytest.approx(.09)
    assert cost(low,1800)==pytest.approx(.045)
    assert cost(Config(2,2,1,8,True),1800)>cost(low,1800)
    assert bounded_seconds(low,.00025,600,CFG["limits"])==pytest.approx(10)
    with pytest.raises(ValueError):
        cost(low,-1)


def test_energy_microjoules_and_wrap():
    reads = [Reading(i*500_000_000,"fixture",x) for i,x in enumerate([95_000_000,99_000_000,2_000_000,6_000_000])]
    assert delta_joules(reads,100_000_000,1,40)==(11.,1)
    assert delta_joules(reads[:2],100_000_000,1,40)==(4.,0)
    for bad in ([],reads[:1],[reads[0],Reading(500_000_000,"",95_000_000)],
                [reads[2],Reading(1_500_000_000,"",1_000_000)],reads[::3],
                [reads[0],Reading(5_000_000,"",100_000_001)]):
        with pytest.raises(ValueError):
            delta_joules(bad,100_000_000,1,40)
    with pytest.raises(ValueError):
        delta_joules(reads,100_000_000,3,40)


def test_graph_direction_and_missingness():
    nodes=[dict(op=k,join=None,depth=0,bytes=None,rows=None) for k in ("HashAggregate","ShuffleExchange","SortMergeJoin","FileSourceScan","FileSourceScan")]
    graph=dict(nodes=nodes,edges=[[1,0],[2,1],[3,2],[4,2]])
    validate_graph(graph)
    assert [n["depth"] for n in nodes]==[0,1,2,3,3]
    graph["edges"].append([0,4])
    with pytest.raises(ValueError):
        validate_graph(graph)


def test_correctness_is_order_independent_and_preserves_duplicates():
    a=ordered([(None,3),(1.,9),(1.,9)])
    b=ordered([(1.+1e-7,9),(None,3),(1.,9)])
    assert compare(a,b)[0]
    assert not compare(a,b[1:])[0]
    assert not compare(a,ordered([(None,3),(1.,9),(9.,1)]))[0]
    assert not compare([[10000000]],[[10000001]])[0]


def row(i, values, **extra):
    t,c,e=values
    result=dict(attempt=i,session="fixture",phase="test",method="random",template="fixture",seed=1,
                runtime_s=t,cost_usd=c,energy_j=e,output_ok=True,status="ok",domain="package-0",
                violations=[],run_id=str(i))
    result.update(extra)
    return result


def test_observed_front_and_regret():
    points=[(1,2,3),(2,1,3),(2,2,4),(1,2,3)]
    assert dominates(points[0],points[2])
    assert not dominates(points[0],points[3])
    assert nondominated(points)==[0,1,3]
    assert hypervolume([(1,2,1),(2,1,1)],(3,3,3))==6
    assert hypervolume([(1,2,1),(1,2,1),(4,4,4)],(3,3,3))==4
    rows=[row(1,(1,.0001,1),violations=["timeout","deadline"],status="timeout"),
          row(2,(45,.003,4500)),row(3,(9,.0006,900)),row(4,(1,.0001,None))]
    assert [r["attempt"] for r in pareto(rows)]==[3]
    assert set(roles(rows).values())=={"3"}
    curves=summarize_session(rows,.1)
    assert curves[0]["regret"] is None and curves[0]["hypervolume"] is None
    assert curves[1]["regret"]==pytest.approx(.4)
    assert curves[-1]["regret"]==pytest.approx(0,abs=1e-8)
    assert curves[-1]["violation_pct"]==25
    assert curves[-1]["cumulative_energy_j"] is None
    assert curves[-1]["cumulative_cost_usd"]==pytest.approx(.0038)
    assert not valid(row(1,(1,1,1),status="incorrect"))
    assert not valid(row(1,(1,1,None)))
    with pytest.raises(ValueError):
        summarize_session([rows[0],{**rows[1],"session":"other"}],0)


def test_attempt_persistence_including_failure_and_timeout(tmp_path):
    path=tmp_path/"fixture.sqlite"
    spec={"limits":CFG["limits"]}
    for i in range(10):
        db=Ledger(path)
        sid=db.session("test","tpch-09","random",CFG["seed"],spec,10)
        c=feasible()[i]
        r=db.reserve(sid,c,{})
        assert r["attempt"]==i+1
        with pytest.raises(Halt):
            db.reserve(sid,c,{})
        db.finish(r["run_id"],dict(status="failed" if i%2 else "timeout",cost_usd=cost(c,12)))
        with pytest.raises(Halt):
            db.finish(r["run_id"],dict(cost_usd=0))
        db.db.close()
    db=Ledger(path)
    db.reject(sid,Config(3,4,1,32,False),"outside grid")
    assert len(db.rows(sid))==10
    with pytest.raises(Halt):
        db.reserve(sid,c,{})
    with pytest.raises(ValueError):
        db.session("test","tpch-09","random",CFG["seed"],spec,11)
    with pytest.raises(Halt):
        db.session("test","tpch-09","random",CFG["seed"],{**spec,"other":True},10)


def test_low_spend_rejection_is_not_an_attempt(tmp_path):
    db=Ledger(tmp_path/"tiny.sqlite")
    sid=db.session("test","tpch-09","random",CFG["seed"],{"limits":{**CFG["limits"],"session_usd":1e-7}},10)
    with pytest.raises(Halt):
        db.reserve(sid,feasible()[0],{})
    assert db.rows()==[]


def test_timeout_kills_own_process(tmp_path):
    with (tmp_path/"log").open("w") as output:
        code,timed=run_process([sys.executable,"-c","import time; time.sleep(10)"],output,.1)
    assert timed and code != 0
