"""Non-submitting recovery checks. All database writes occur in pytest temporary storage."""
from contextlib import closing
import shutil
import sqlite3

import pytest

from tuner import ledger, offline, online, provenance, thermal
from tuner.common import ROOT, RESULTS
from tuner.ledger import Halt
from benchmarks.generate import manifest


def test_disconnected_guard_stops_before_any_submission(monkeypatch):
    monkeypatch.setattr(thermal,"ac_connected",lambda:False)
    monkeypatch.setattr(thermal,"package_c",lambda:40.)
    monkeypatch.setattr(thermal,"available_gib",lambda:10.)
    with pytest.raises(Halt,match="AC disconnected"):
        thermal.wait_for_headroom(3.75,cooldown=0)


def test_power_loss_cannot_start_an_online_budget(monkeypatch):
    monkeypatch.setattr(thermal, "ac_connected", lambda: False)
    monkeypatch.setattr(online, "Ledger", lambda: pytest.fail("Do not create sessions on battery"))
    monkeypatch.setattr(online, "verify", lambda: pytest.fail("Check power before loading inputs"))
    for dev, timing in ((True, True), (True, False), (False, False)):
        with pytest.raises(Halt, match="AC disconnected"):
            online.evaluate(development=dev, runtime_only=timing)


def test_rehearse_current_prefix_on_copy(tmp_path,monkeypatch):
    """Stop the real collector at the first missing row on a private copy of the saved design."""
    original=RESULTS/"runs.sqlite"
    design=RESULTS/"design/runtime-offline.json"
    if not (original.exists() and design.exists() and (ROOT/"evidence/m5/pilot.json").is_file()):
        pytest.skip("requires a local timing collection")
    dst=tmp_path/"results"
    (dst/"design").mkdir(parents=True)
    shutil.copyfile(design,dst/"design/runtime-offline.json")
    with closing(sqlite3.connect(original.as_uri()+"?mode=ro",uri=True)) as source:
        with closing(sqlite3.connect(dst/"runs.sqlite")) as target:
            source.backup(target)
    monkeypatch.setattr(ledger,"ROOT",tmp_path)
    for module in (ledger,offline,provenance):
        monkeypatch.setattr(module,"RESULTS",dst)
    db=ledger.Ledger()
    before=db.rows()
    m=manifest()
    summary=provenance.check_design(before,m,True)
    if not summary or any(r["status"]=="pending" for r in before):
        pytest.skip("check a quiet boundary between offline submissions")
    selected=[]
    def unavailable():
        raise PermissionError("Fixture. No meter access.")
    def observe(name,grid,n,seed):
        seq=provenance.sampling_order(name,grid,n,seed)
        done=[r for r in before if r["template"]==name and r["phase"].startswith("runtime-")]
        selected.append(dict(template=name,config=list(seq[len(done)]),round=len(done)+1,
                             phase="runtime-training" if m["workloads"][name]["split"]=="train"
                                   else "runtime-validation"))
        return seq
    monkeypatch.setattr(offline,"Ledger",lambda:db)
    monkeypatch.setattr(offline,"verify",lambda:m)
    monkeypatch.setattr(offline,"Package",unavailable)
    monkeypatch.setattr(offline,"sampling_order",observe)
    monkeypatch.setattr(thermal,"ac_connected",lambda:False)
    monkeypatch.setattr(offline,"submit",lambda *a,**k:pytest.fail("No submissions allowed in recovery tests"))
    if summary["complete"]:
        offline.collect(runtime_only=True)
        assert not selected
    else:
        with pytest.raises(Halt,match="AC disconnected"):
            offline.collect(runtime_only=True)
        assert selected==[summary["next_slot"]]
        print("Resume target on isolated ledger",selected[0])
    assert before==db.rows()
    db.db.close()
