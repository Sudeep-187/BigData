"""The following charts use tiny, isolated fixtures. They never enter the run index."""
import pandas as pd
import pytest

from dashboard.figures import comparison_chart,initial_chart,package_chart


def test_package_chart_follows_wrap_and_rejects_bad_total():
    meter=dict(domain="package-0",unit="microjoules",error=None,range_uj=100000000,
               samples=[dict(mono_ns=t,uj=u) for t,u in (
                   (0,95000000),(250000000,4000000),(500000000,11000000))],
               wraps=1,energy_j=16.)
    fig=package_chart(meter)
    assert list(fig.data[0].x)==[0,.25,.5]
    assert list(fig.data[0].y)==[0.,9.,16.]
    for change in (dict(wraps=0),dict(energy_j=0),dict(domain="core"),dict(samples=[])):
        with pytest.raises(ValueError):
            package_chart({**meter,**change})


def test_comparison_styles_do_not_connect_distinct_sessions():
    rows=pd.DataFrame([dict(method=m,session=s,attempt=i,regret=y)
                      for m,s,i,y in (("default","d",1,.8),("random","r",2,.1),("random","r",1,.5),
                                      ("full","f",1,.4),("full","f",2,None))])
    fig=comparison_chart(rows,"regret","Empirical regret")
    assert [trace.name for trace in fig.data]==["GraphSAGE + BO","Random search","Spark defaults"]
    assert list(fig.data[1].x)==[1,2] and not fig.data[0].connectgaps
    assert list(fig.data[-1].x)==[1]
    rows.loc[1,"session"]="different"
    with pytest.raises(ValueError):
        comparison_chart(rows,"regret","Empirical regret")


def test_predicted_3d_chart_uses_predictions_alone():
    items=[dict(config=[1,2,1,p,False],predicted=[float(i+1),.0001,33.-i],front=bool(i))
           for i,p in enumerate((8,16,32))]
    prediction=dict(predictions=items,initial=items[1]["config"],objectives=["runtime_s","cost_usd","energy_j"])
    fig=initial_chart(prediction)
    assert sum(len(t.x) for t in fig.data)==len(items)
    assert len(fig.data[-1].x)==1 and fig.data[-1].z[0]==32.
    with pytest.raises(ValueError):
        initial_chart({**prediction,"runtime_only":True})
