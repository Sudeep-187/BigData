"""Synthetic tabular and graph fixtures exercise code only. No fixture enters results/."""
import math
from copy import deepcopy
import pytest
from tuner.common import CFG
from tuner.resources import feasible
from tuner.optimizer import choose, bayesian, as_maximization, admissible, safety_weight
from tuner.dataset import Example, check_coverage
from tuner.model import (preprocess, train_model, load_model, graph_tensor, predict_pool, rank)


def node(op, depth):
    return {"op":op,"join":None,"depth":depth,"bytes":None,"rows":None}


def data():
    graphs = {"A":{"nodes":[node("Filter",0),node("Scan",1)],"edges":[[1,0]]},
              "B":{"nodes":[node("Sort",0),node("Scan",1)],"edges":[[1,0]]},
              "V":{"nodes":[node("Unseen",0)],"edges":[]}}
    pool=feasible()
    train=[Example("AB"[i%2],str(i),pool[i*5],2.0,1,(i+2.,i*3.+1.)) for i in range(12)]
    val=[Example("V","v"+str(i),pool[i],3.,2,(7.+i,14.+6*i)) for i in range(3)]
    m={"split_id":"test-only","version":"fixture","workloads":{"A":{"split":"train"},"B":{"split":"train"},
                                                               "V":{"split":"validation"},"SECRET":{"split":"test"}}}
    return graphs,train,val,m


def test_no_leakage_or_post_run_identifiers():
    graphs,train,val,m=data()
    prep=preprocess(train,graphs)
    assert "Unseen" not in prep["vocab"]
    assert "SECRET" not in str(prep)
    a=graph_tensor(graphs["V"],prep)
    assert a.x[0,0]==1 and a.edge_index.shape==(2,0)
    with pytest.raises(ValueError):
        check_coverage(train+val,val,m)


def test_graphsage_roundtrip(tmp_path):
    graphs,train,val,m=data()
    cfg={**CFG["training"],"epochs":5,"batch":4,"patience":4}
    report=train_model(train,val,graphs,m,tmp_path,runtime_only=False,config=cfg)
    model,prep=load_model(tmp_path,m,runtime_only=False)
    assert report["labels"]==["runtime_s","energy_j"]
    assert model.conv2.out_channels==64
    pool=feasible()[:25]
    embedding,pred=predict_pool(model,prep,graphs["V"],{"input_bytes":10,"tables":["t"]},pool)
    assert len(embedding)==64 and len(pred)==25 and all(len(p)==3 for p in pred)
    assert all(math.isfinite(x) and x>0 for p in pred for x in p)
    i,front,_=rank(pool,pred)
    assert i in front
    with pytest.raises(ValueError):
        load_model(tmp_path,m,runtime_only=True)
    with pytest.raises(ValueError):
        load_model(tmp_path,{**m,"version":"other"},runtime_only=False)


def fixture_rows():
    examples = []
    for i,(idx,t,c,e) in enumerate([(0,10,.001,80),(34,8,.002,90),(91,15,.0008,70),(161,9,.0012,75)]):
        examples.append(dict(session="fixture",config=list(feasible()[idx]),run_id=str(i),attempt=i+1,
                            status="ok",runtime_s=t,cost_usd=c,energy_j=e,domain="package-0",
                            output_ok=True,violations=[]))
    return examples


def test_qlognehvi_fits_real_library():
    history=fixture_rows()
    pool=admissible(history,8,.03,300,CFG["limits"])[:18]
    assert all(x<0 for x in as_maximization(history[0]))
    assert as_maximization(history[0])[0] < as_maximization(history[1])[0]
    for single,method in [(False,"qLogNEHVI"),(True,"qLogNEI")]:
        c,meta=bayesian(pool,history,seed=413,left=.03,limits=CFG["limits"],runtime_only=single,
                        options={**CFG["online"], "gp_maxiter":8,"scoring_batch":5,"samples":16})
        assert c in pool and meta["reason"]==method
        assert len(meta["observations"])==4 and math.isfinite(meta["acq_log"])


def test_no_gnn_initializer_constraints_and_failure():
    history=fixture_rows()
    hist = [{**r,"status":"failed","energy_j":None} for r in history]
    pool=admissible(hist,9,.03,320,CFG["limits"])
    assert not set(map(tuple,(r["config"] for r in history))) & set(pool)
    assert admissible(hist,9,1e-10,320,CFG["limits"])==[]
    c,meta=choose("no_gnn",pool,hist,123,CFG["limits"],.03)
    assert c in pool and meta["reason"]=="conservative fallback"
    assert safety_weight(c,hist)<1
    with pytest.raises(ValueError):
        choose("full",pool,[],123,CFG["limits"],.03,prediction={"runtime_only":True})
    with pytest.raises(ValueError):
        admissible(hist+[{**hist[0],"session":"leak"}],9,.03,320,CFG["limits"])


def test_full_first_three_do_not_mix_measured_and_predicted():
    start=feasible()[:6]
    pred=dict(runtime_only=False,initial=list(start[1]),rule="fixture",predicted=[1,2,3],
              checkpoint_sha256="fixture",predictions=[dict(config=list(c),distance=i/10,predicted=[1,2,3],front=i==1)
                                                    for i,c in enumerate(start)])
    tried=[]
    for i in range(3):
        pool=[c for c in start if c not in [tuple(r["config"]) for r in tried]]
        c,meta=choose("full",pool,tried,42,CFG["limits"],.02,prediction=pred)
        assert c in pool
        if not tried:
            assert c==start[1]
        tried.append(dict(config=list(c),session="fixture",method="full"))
    assert len({tuple(r["config"]) for r in tried})==3
