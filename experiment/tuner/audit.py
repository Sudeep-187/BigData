"""Independent reconciliation of persisted decisions, outcomes, cost, execution and energy."""
from collections import Counter, defaultdict
from datetime import datetime
import math
from pathlib import Path
from .common import CFG, ROOT, RESULTS, key, digest, read, save, utc
from .energy import Reading, delta_joules
from .ledger import Ledger
from .events import audit as event_audit
from .metrics import valid, pareto
from .plan import read_plan, validate_graph
from .resources import Config, cost
from .validation import verify_output
from .provenance import check_design, check_model_inputs, check_fgcs
from benchmarks.generate import verify


def ensure(ok,issue):
    if not ok:
        raise ValueError(issue)


def check_meter(row, meter):
    """Check both time boundaries and recompute joules from the raw package trace."""
    uid = row["run_id"]
    ensure(meter.get("device") == "/sys/class/powercap/intel-rapl:0/energy_uj"
           and meter.get("access") in {"powercap", "authorized local read-only descriptor"}
           and meter.get("unit") == "microjoules" and not meter.get("error"),
           "Invalid package counter description " + uid)
    samples = [Reading(**s) for s in meter["samples"]]
    joules, wraps = delta_joules(samples, meter["range_uj"], row["limits"]["gap_s"], row["limits"]["max_package_w"])
    interval = (samples[-1].mono_ns - samples[0].mono_ns) / 1e9
    ensure(meter["domain"] == row["domain"] == "package-0" and abs(interval - row["runtime_s"]) < .15,
           "Energy time-window mismatch " + uid)
    stamps = [datetime.fromisoformat(t) for t in [row["start_utc"], *(s.time_utc for s in samples), row["end_utc"]]]
    ensure(all(t.utcoffset() is not None for t in stamps) and stamps == sorted(stamps),
           "Sample timestamps out of order or outside the recorded submission " + uid)
    ensure(wraps == meter["wraps"] and abs(joules-row["energy_j"]) < 1e-9
           and meter["energy_j"] == row["energy_j"]
           and meter["sample_interval_s"] == row["limits"]["sample_interval_s"], "Energy mismatch " + uid)
    return len(samples)


def check_session(rows):
    phase, method = rows[0]["phase"], rows[0]["method"]
    limit=rows[0]["limits"]
    ensure(len({r["session"] for r in rows})==1,"Merged unrelated sessions")
    ensure([r["attempt"] for r in rows]==list(range(1,len(rows)+1)),"Non-contiguous attempt numbers")
    if phase in ("test","development"):
        ensure(len(rows)<=min(10,limit["attempts"]),"Over ten attempts")
        ensure(method!="default" or len(rows)==1,"Repeated default")
        ensure(len(set(tuple(r["config"]) for r in rows))==len(rows),"Duplicate online candidate")
        if method=="full":
            forecast=read(ROOT/rows[0]["decision"]["pre_run_forecast"])
            ensure(forecast["initial"]==rows[0]["config"] and not forecast["runtime_only"],"Incorrect first choice")
            ensure(forecast["decision_time"] <= rows[0]["decision_utc"],"Forecast not recorded in advance")
    seen=set()
    paid=0.
    for row in rows:
        decision=row["decision"]
        selected=decision.get("observations",[])+decision.get("replayed",[])
        ensure(set(selected)<=seen,"Future or cross-session observation")
        ensure(row["reserved_usd"]+paid<=limit["session_usd"]+1e-12,"Reservation exceeds cap")
        paid+=row["cost_usd"]
        seen.add(row["run_id"])
    if paid>limit["session_usd"]+1e-12:
        ensure("spend" in rows[-1].get("violations",[]),"Unrecorded budget exceedance")
    ensure(all(valid(row) for row in pareto(rows)),"Ineligible Pareto point")


def audit():
    m=verify()
    store=Ledger()
    rows=store.rows()
    designs, models = {}, {}
    for kind in ("runtime", "measured"):
        design = check_design(rows, m, runtime_only=kind == "runtime")
        if design:
            designs[kind] = design
        parent = RESULTS / "models" / kind
        if (parent / "latest.json").is_file():
            folder = parent / read(parent / "latest.json")["id"]
            models[kind] = check_model_inputs(rows, m, folder, runtime_only=kind == "runtime")
    tests = [r for r in rows if r["phase"] == "test"]
    seal = None
    if tests or (RESULTS/"frozen.json").exists():
        from .freeze import assemble
        from .online import latest_model
        folder = latest_model()
        check_design(rows, m, False, require_complete=True)
        check_model_inputs(rows, m, folder, False, require_complete=True)
        protocol = key(read(RESULTS/"protocol.json"))
        ensure(all(r["protocol"] == protocol for r in tests), "Test protocol changed")
        proof = assemble(m, folder, [r["decision_utc"] for r in tests], protocol)
        seal = proof["sealed_utc"]
        expected = {item["session"]: item for item in proof["forecasts"]}
        for row in tests:
            if row["method"] == "full":
                sid = row["session"]
                path = RESULTS/"predictions"/(key(sid)+".json")
                ensure(sid in expected and ROOT/row["decision"]["pre_run_forecast"] == path,
                       "Wrong pre-test forecast for " + sid)
                if row["attempt"] == 1:
                    ensure(row["config"] == expected[sid]["initial"], "Wrong first allocation")
    by_id = {r["run_id"]: r for r in rows}
    ids=set()
    groups=defaultdict(list)
    active=[]
    records=[]
    gmeta={}
    for name in m["workloads"]:
        meta,g=read_plan(m,name)
        validate_graph(g)
        ensure(meta["graph_id"]==key(g) and not meta["job_ids"],"Faulty plan graph "+name)
        gmeta[name]=meta
    for row in rows:
        uid=row["run_id"]
        ensure(uid not in ids,"Duplicate run ID")
        ids.add(uid)
        if row["method"] == "fgcs":
            check_fgcs(row, groups[row["session"]], by_id)
        groups[row["session"]].append(row)
        if row["status"]=="pending":
            active.append(uid)
            continue
        folder=RESULTS/"raw"/uid
        info=read(folder/"decision.json")
        outcome=read(folder/"outcome.json")
        ensure(row=={**info,**outcome},"Inconsistent raw record "+uid)
        ensure(row["tariff"]==CFG["tariff"] and row["cluster"]==CFG["cluster"],"Resource or price mismatch "+uid)
        ensure(row["spark"]==CFG["spark_version"],"Spark version mismatch "+uid)
        c=Config(*row["config"])
        ensure(not c.rejection(row["host"]["available_gib"]),"Infeasible configuration "+uid)
        w=m["workloads"][row["template"]]
        ensure(w["split"]==row["split"] and row["split_id"]==m["split_id"] and row["version"]==m["version"],"Input mismatch "+uid)
        ensure(row["graph_id"]==gmeta[row["template"]]["graph_id"],"Plan mismatch "+uid)
        ensure((w["split"]=="test")== (row["phase"]=="test"),"Held-out template appeared outside the test phase")
        if w["split"]=="test":
            ensure(row["energy_required"],"Timing-only evaluation on held-out template")
        seconds=row.get("runtime_s")
        if seconds is not None:
            ensure(row["decision_utc"]<=row["start_utc"]<=row["end_utc"],"Invalid wall clock order "+uid)
            ensure(abs(row["cost_usd"]-cost(c,seconds))<1e-11,"Incorrect cost "+uid)
            if seconds>row["limits"]["deadline_s"]:
                ensure("deadline" in row["violations"],"Unreported deadline overrun "+uid)
        if row.get("energy_j") is not None:
            check_meter(row, read(folder/"energy.json"))
        if row["status"]=="ok":
            ensure(valid(row,row["energy_required"]),"Invalid accepted outcome "+uid)
            details=event_audit(folder)
            ensure(all(row[k]==v for k,v in details.items()),"Spark evidence mismatch "+uid)
            allocation=details["actual"]["executors"]
            ensure(len(allocation)==c.n and all(a["cores"]==c.c and a["memory_mib"]==1024*c.m for a in allocation.values()),"Allocation mismatch "+uid)
            verified=verify_output(m,row["template"],folder)
            ensure(verified["output_ok"] and all(row[k]==v for k,v in verified.items()),"Output mismatch "+uid)
        records.append({"run":uid,"decision":digest(folder/"decision.json"),"outcome":digest(folder/"outcome.json"),
                        "driver":digest(folder/"driver.log") if (folder/"driver.log").is_file() else None,
                        "meter":digest(folder/"energy.json") if (folder/"energy.json").is_file() else None,
                        "events":digest(folder/"events"/row["application"]) if row.get("application")
                                  and (folder/"events"/row["application"]).is_file() else None})
    for session in groups.values():
        check_session(session)
    report=dict(checked_at=utc(),forecast_sealed_utc=seal,rows=len(rows),completed=len(records),pending=active,templates=len(gmeta),
                offline_designs=designs,models=models,fgcs_proposals=sum(r["method"]=="fgcs" and r["attempt"]>1 for r in rows),
                sessions=len(groups),outcomes=dict(Counter(r["status"] for r in rows)),phase_counts=dict(Counter(r["phase"] for r in rows)),
                paired=sum(bool(valid(r)) for r in rows),pre_action_plans=len(gmeta),
                test_submissions=sum(r["phase"]=="test" for r in rows),evidence_digest=key(records))
    save(RESULTS/"audit.json",report)
    save(RESULTS/"integrity.json",records)
    print(report)
    return report
