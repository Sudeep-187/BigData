"""Isolated test inputs and read-only checks of stored package traces."""
from copy import deepcopy
from itertools import permutations

import pytest

from report.independent import check_trace, undominated, volume
from tuner.common import RESULTS, read
from tuner.ledger import Halt
from tuner.metrics import hypervolume


def test_geometric_union_has_two_independent_implementations():
    # The boxes have volumes 8 and 6. The overlap has volume 4.
    points = [(1,1,1),(0,2,1),(2,2,2)]
    assert undominated(dict(enumerate(points))) == {0,1}
    for ordering in permutations(points):
        assert volume(ordering,[3,3,3]) == hypervolume(ordering,[3,3,3]) == 10
    assert volume([[3,3,0]],[3,3,3]) == 0
    assert volume(points*2,[3,3,3]) == 10
    with pytest.raises(ValueError):
        volume(points*4,[3,3,3])


def test_real_meter_cross_check_and_tampering():
    if not (RESULTS/"runs.sqlite").exists():
        pytest.skip("Requires a recorded application")
    from dashboard.views import load
    row = next((r for r in load()[0] if r.get("energy_j") is not None),None)
    if not row:
        pytest.skip("No package trace available")
    meter=read(RESULTS/"raw"/row["run_id"]/"energy.json")
    assert check_trace(row,meter)==len(meter["samples"])
    for change in ({"domain":"core"}, {"wraps":meter["wraps"]+1}, {"energy_j":None}, {"error":"read"}):
        with pytest.raises(ValueError):
            check_trace(row,{**meter,**change})
    for k in ("uj","mono_ns"):
        altered=deepcopy(meter)
        altered["samples"][1][k]=altered["samples"][0][k]
        with pytest.raises(ValueError):
            check_trace(row,altered)


def test_paid_development_paths_cannot_touch_the_evaluation_split():
    from tuner.online import development_methods, evaluate
    from tuner.common import ROOT
    splits=read(ROOT/"config/splits.json")
    m=dict(workloads={name:dict(split=split) for split,names in splits.items() for name in names})
    assert development_methods(m)==(["tpch-06"],["full"])
    names,methods=development_methods(m,baseline_check=True)
    assert names==["tpch-03"] and methods==["default","fgcs","runtime_bo"]
    assert not set(names)&set(development_methods(m,runtime_only=True)[0])
    with pytest.raises(Halt):
        evaluate(baseline_check=True)
    with pytest.raises(Halt):
        evaluate(development=True,baseline_check=True,runtime_only=True)
    for baseline in (False, True):
        mm=deepcopy(m)
        mm["workloads"]["tpch-03" if baseline else "tpch-06"]["split"]="test"
        with pytest.raises(Halt):
            development_methods(mm,baseline_check=baseline)
