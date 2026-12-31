"""Check a BD-08 review directory offline. Uses only the Python standard library."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys
if __package__:
    from .independent import check_trace, check_online, feasible
else:
    from independent import check_trace, check_online, feasible


def h(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def data(file):
    return json.loads(file.read_text())


def csv_rows(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canon(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def check_seal(results, summary, splits, audit, rows):
    """Rebuild the static grid independently and check every pre-test file."""
    cfg = summary["config"]
    tests = [r for r in rows if r["phase"] == "test"]
    if not tests and not (results/"frozen.json").exists():
        return
    seal = data(results/"frozen.json")
    protocol = canon(data(results/"protocol.json"))
    checkpoint = summary["models"]["measured"]["metrics"]["checkpoint_sha256"]
    require(seal["sealed_utc"] == audit["forecast_sealed_utc"]
            and seal["checkpoint_sha256"] == checkpoint and seal["protocol"] == protocol
            and seal["split_id"] == canon(splits) and seal["version"] == summary["version"]
            and all(seal["sealed_utc"] <= r["decision_utc"] and r["protocol"] == protocol for r in tests),
            "Invalid pre-test seal or protocol")
    cluster = cfg["cluster"]
    grid = [x for x in itertools.product(*(cfg["knobs"][k] for k in "ncmpa"))
            if x[0]*x[1] <= cluster["cores"] and x[0]*x[2] <= cluster["heap_gib"]]
    require(len(grid) == seal["pool_size"] and canon(grid) == seal["pool_sha256"],
            "Unexpected forecast grid")
    expected = [f"test/{name}/full/{seed}" for seed in cfg["seeds"] for name in splits["test"]]
    require([f["session"] for f in seal["forecasts"]] == expected, "Incomplete pre-test seal")
    for entry in seal["forecasts"]:
        path = results/"predictions"/(canon(entry["session"])+".json")
        pred = data(path)
        require(h(path) == entry["file_sha256"] and pred["decision_time"] <= seal["sealed_utc"]
                and pred["checkpoint_sha256"] == checkpoint
                and canon([p["config"] for p in pred["predictions"]]) == seal["pool_sha256"]
                and all(pred[k] == entry[k] for k in ("template","graph_id","initial","predicted","decision_time","inference_s"))
                and entry["session"] == f"test/{entry['template']}/full/{entry['seed']}",
                "Forecast differs from seal for " + entry["session"])
        for r in tests:
            if r["session"] == entry["session"] and r["attempt"] == 1:
                decision = r["decision"]
                require(results.parent/decision["pre_run_forecast"] == path
                        and decision["precomputed_inference_s"] == pred["inference_s"] <= decision["overhead_s"]
                        and r["config"] == entry["initial"], "First choice or overhead mismatch")


def check_previews(results, summary, manifest, splits, graphs):
    """Check the saved rankings using standard Python only. Never deserialize a checkpoint."""
    runtime=summary["models"].get("runtime")
    if runtime is None or not runtime["forecasts"]:
        return 0
    directory=results/"previews"/runtime["id"]
    index=data(directory/"index.json")
    fingerprint=runtime["metrics"]["checkpoint_sha256"]
    require(index["version"]==manifest["version"] and index["id"]==runtime["id"]
            and index["checkpoint_sha256"]==fingerprint and index["predictions"]==runtime["forecasts"]
            and index["forecast_digest"]==canon(index["predictions"]), "Changed timing forecasts")
    require([row["template"] for row in index["predictions"]]==splits["test"],"Unexpected preview templates")
    config=summary["config"]
    cluster,tariff=config["cluster"],config["tariff"]
    checked=0
    for row in index["predictions"]:
        name=row["template"]
        preview=data(directory/(name+".json"))
        require(preview["template"]==name and preview["version"]==manifest["version"]
                and preview["graph_id"]==row["graph_id"]==graphs[name] and preview["runtime_only"]
                and preview["objectives"]==["runtime_s","cost_usd"] and preview["checkpoint_sha256"]==fingerprint
                and preview["split_id"]==manifest["split_id"] and len(preview["embedding"])==64,
                "Unexpected forecast source for "+name)
        items=preview["predictions"]
        choices=[]
        for c in itertools.product(*(config["knobs"][k] for k in "ncmpa")):
            n,cores,m,_,_=c
            required=n*(m+cluster["native_gib_per_executor"])+cluster["driver_gib"]+cluster["reserve_gib"]
            if n*cores <= cluster["cores"] and n*m <= cluster["heap_gib"] and required<=preview["available_gib"]:
                choices.append(list(c))
        require(choices==[x["config"] for x in items] and len(items)==row["candidates"]>0,"Candidate pool mismatch")
        points=[]
        for item in items:
            n,c,m,p,a=item["config"]
            seconds,price=item["predicted"]
            rate=(n*c+cluster["driver_cores"])*tariff["cpu_hour"]+(n*m+cluster["driver_gib"])*tariff["gib_hour"]
            require(math.isfinite(seconds) and seconds>0 and math.isclose(price,seconds*rate/3600),
                    "Invalid forecast cost for "+name)
            points.append((seconds,price))
        limits=[(min(col),max(col)) for col in zip(*points)]
        front=[]
        for item,point in zip(items,points,strict=True):
            keep=not any(other!=point and other[0]<=point[0] and other[1]<=point[1] for other in points)
            distance=math.sqrt(sum(((v-lo)/(hi-lo or 1))**2 for v,(lo,hi) in zip(point,limits)))
            require(item["front"]==keep and math.isclose(distance,item["distance"],abs_tol=1e-10),
                    "Incorrect ranking for "+name)
            if keep:
                front.append(item)
        best=min(front,key=lambda x:(x["distance"],x["config"]))
        require(len(front)==row["predicted_front"] and best["config"]==preview["initial"]==row["controls"]
                and best["predicted"]==preview["predicted"]==[row["forecast_s"],row["modeled_usd"]],
                "First choice mismatch for "+name)
        checked+=len(items)
    return checked


def check_capacity(root,summary,manifest):
    """The larger scale has its own input identity, storage and one attempt per training template."""
    cap=summary.get("capacity")
    if not cap:
        return 0
    folder=root/"results/capacity"
    base=root/"data/capacity-sf16"
    source=data(base/"manifest.json")
    audit=data(folder/"audit.json")
    inventory=data(folder/"integrity.json")
    by_id={r["run"]:r for r in inventory}
    require(cap==data(folder/"summary.json") and cap["split"]=="train" and cap["version"]!=manifest["version"]
            and cap["version"]==source["version"]==canon({k:v for k,v in source.items() if k not in ("created","version")})
            and source["split_id"]==manifest["split_id"] and source["sources"]["tpch"]["scale"]==16
            and source["sources"]["tpch"]["sql_source_version"]==manifest["version"]
            and cap["bytes"]==sum(t["bytes"] for t in source["sources"]["tpch"]["tables"].values())
            and {s["template"] for s in cap["templates"]}==set(source["workloads"])=={"tpch-06","tpch-03","tpch-01"},
            "Wrong capacity input or template coverage")
    require(audit["completed"]==len(by_id)==len(cap["templates"])==3 and not audit["pending"]
            and not audit["test_submissions"] and canon(inventory)==audit["evidence_digest"],
            "Separate capacity evidence mismatch")
    db=(folder/"runs.sqlite").as_uri()+"?mode=ro"
    with sqlite3.connect(db,uri=True) as con:
        require(con.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"Capacity database failed")
        records={uid:(json.loads(d),json.loads(o)) for uid,d,o in con.execute("SELECT run_id, decision, outcome FROM attempts")}
    main_ids={r["run"] for r in data(root/"results/integrity.json")}
    require(records.keys()==by_id.keys() and not main_ids.intersection(records),"Capacity rows leaked into main study")
    for item in cap["templates"]:
        uid=item["run_id"]
        d,o=records[uid]
        name=d["template"]
        raw=folder/"raw"/uid
        meta=folder/"plans"/cap["version"]/name
        require(d["version"]==cap["version"] and d["phase"]=="pilot" and d["method"]=="capacity-sf16"
                and d["split"]==source["workloads"][name]["split"]==manifest["workloads"][name]["split"]=="train"
                and d["attempt"]==1 and d==data(raw/"decision.json") and o==data(raw/"outcome.json")
                and d["graph_id"]==canon(data(meta/"graph.json"))==data(meta/"meta.json")["graph_id"]
                and not data(meta/"meta.json")["job_ids"] and all(v=={**d,**o}.get(k) for k,v in item.items()),
                "Invalid capacity attempt "+uid)
        for field in ("decision","outcome","meter"):
            if by_id[uid][field]:
                path=raw/(("energy" if field=="meter" else field)+".json")
                require(h(path)==by_id[uid][field],"Changed capacity evidence "+uid)
        for role,value in source["workloads"][name]["sql_sha256"].items():
            require(h(base/"sql"/(name+"."+role+".sql"))==value==manifest["workloads"][name]["sql_sha256"][role],
                    "Changed query in capacity check")
        if o.get("energy_j") is not None:
            check_trace({**d,**o},data(raw/"energy.json"))
    return len(records)


def check(root):
    root=root.resolve()
    archive=root.parent
    sums=archive/"SHA256SUMS"
    verified=0
    if sums.is_file():
        for row in sums.read_text().splitlines():
            digest,name=row.split("  ",1)
            target=(archive/name).resolve()
            require(target.is_relative_to(archive) and target.is_file() and h(target)==digest,
                    f"File does not match the package inventory: {name}")
            verified+=1
    results=root/"results"
    tables=results/"tables"
    index=data(tables/"index.json")
    summary=data(tables/"study.json")
    audit=data(results/"audit.json")
    ledger=results/"runs.sqlite"
    require(h(tables/"study.json")==index["study_sha256"],"Changed study summary")
    if index.get("note_sha256"):
        require(h(tables/"results.md")==index["note_sha256"],"Changed results note")
    for k,digest in {**index["files"],**index["csv"]}.items():
        require(h(tables/k)==digest,"Export digest differs for "+k)
    for k,n in index["table_rows"].items():
        require(len(csv_rows(tables/(k+".csv")))==n,k+" count differs")
    with sqlite3.connect(ledger.as_uri()+"?mode=ro",uri=True) as con:
        con.execute("PRAGMA query_only = ON")
        con.execute("BEGIN")
        require(con.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite consistency check failed")
        rows=con.execute("SELECT run_id, decision, outcome, charged FROM attempts ORDER BY rowid").fetchall()
    exported=csv_rows(tables/"runs.csv")
    obs={x["run_id"]:x for x in exported}
    require(len(rows)==len(exported)==len(obs)==audit["completed"]==summary["counts"]["closed"]
            and not audit["pending"],"Inconsistent attempt count")
    manifest=data(root/"data/pilot-v2/manifest.json")
    splits=data(root/"config/splits.json")
    templates=[k for family in splits.values() for k in family]
    require(len(templates)==len(set(templates))==len(manifest["workloads"]),"Overlapping template groups")
    common=summary["version"]
    require(index["version"]==manifest["version"]==common==
            canon({k:v for k,v in manifest.items() if k not in ("version","created")}),"Mismatched input identity")
    require(canon(splits)==manifest["split_id"]==summary["split_id"],"Split fingerprint mismatch")
    require(data(root/"config/study.json")==summary["config"],"Study configuration mismatch")
    graphs={}
    for name in templates:
        spec=manifest["workloads"][name]
        require(name in splits[spec["split"]],"Template differs from split "+name)
        for role,expected in spec["sql_sha256"].items():
            require(h(root/"data/pilot-v2/sql"/(name+"."+role+".sql"))==expected,"Changed SQL for "+name)
        p=results/"plans"/common/name
        meta=data(p/"meta.json")
        g=data(p/"graph.json")
        ghash=hashlib.sha256(json.dumps(g,sort_keys=True,allow_nan=False,ensure_ascii=False).encode()).hexdigest()
        require(meta["version"]==common and meta["template"]==name and meta["job_ids"]==[]
                and meta["graph_id"]==ghash and h(p/"physical.txt")==meta["raw_sha256"],
                "Wrong pre-action plan for "+name)
        graphs[name]=ghash
    integrity=data(results/"integrity.json")
    require(canon(integrity)==audit["evidence_digest"] and len(integrity)==len(rows),
            "Different evidence inventory")
    trace={r["run"]:r for r in integrity}
    submitted=paired=meter_samples=0
    full_rows=[]
    for uid,decision,outcome,charged in rows:
        require(outcome is not None,"Open reservation in the snapshot")
        d=json.loads(decision)
        o=json.loads(outcome)
        observed={**d,**o}
        full_rows.append(observed)
        raw=results/"raw"/uid
        for nm,expected in (("decision",d),("outcome",o)):
            file=raw/(nm+".json")
            require(data(file)==expected and h(file)==trace[uid][nm],nm+" differs for "+uid)
        require(d["run_id"]==uid and d["version"]==common and d["template"] in splits[d["split"]]
                and d["graph_id"]==graphs[d["template"]],"Wrong template or graph for "+uid)
        require((d["phase"]=="test")==(d["split"]=="test"),"Template leakage")
        row=obs[uid]
        require(d["tariff"]==summary["config"]["tariff"] and d["cluster"]==summary["config"]["cluster"]
                and d["spark"]==summary["config"]["spark_version"] and d["split_id"]==summary["split_id"]
                and (row["correct_timing"]=="True")==feasible(observed,summary["config"],False)
                and (row["eligible_3d"]=="True")==feasible(observed,summary["config"]),
                "Study parameters or eligibility differ for "+uid)
        seconds=o.get("runtime_s")
        require(d["session"]==row["session"] and int(row["attempt"])==d["attempt"]
                and row["status"]==o["status"] and charged==o["cost_usd"]==float(row["cost_usd"]),
                "Wrong charge or status for "+uid)
        n,c,m,p,a=d["config"]
        require([n,c,m,p]==[int(row[k]) for k in ("n","c","m","p")] and str(a)==row["a"],
                "Controls differ for "+uid)
        if seconds is not None:
            t=d["tariff"]
            hourly=(n*c+d["cluster"]["driver_cores"])*t["cpu_hour"]+(n*m+d["cluster"]["driver_gib"])*t["gib_hour"]
            require(float(row["runtime_s"])==seconds and math.isclose(charged,seconds/3600*hourly),
                    "Runtime or rate differs for "+uid)
        if o["status"]=="ok":
            allocation=data(raw/"allocation.json")
            final=data(raw/"allocation_end.json")
            app=data(raw/"application.json")
            require(allocation==o["actual"] and allocation["valid"] and final["valid"] and
                    allocation["executors"]==final["executors"] and len(allocation["executors"])==n and
                    all(e["cores"]==c and e["memory_mib"]==1024*m for e in allocation["executors"].values())
                    and allocation["application"]==app["application"]==o["application"] and app["job_ids"] and
                    o["tasks"]>0 and o["output_ok"], "Incorrect Spark evidence for "+uid)
        if trace[uid]["meter"]:
            require(h(raw/"energy.json")==trace[uid]["meter"],"Wrong meter record for "+uid)
        if o.get("energy_j") is None:
            require(row["energy_j"]=="" and row["eligible_3d"]=="False","Missing energy presented as real")
        else:
            require(float(row["energy_j"])==o["energy_j"],"Energy differs")
            meter_samples+=check_trace(observed,data(raw/"energy.json"))
            paired+=1
        submitted+=int(d["phase"]=="test")
    require(submitted==audit["test_submissions"] and paired==summary["counts"]["measured"],
            "Coverage mismatch")
    check_seal(results, summary, splits, audit, full_rows)
    run_to_template={k:r["template"] for k,r in obs.items()}
    for typ,model in summary["models"].items():
        folder=results/"models"/typ/model["id"]
        metrics=data(folder/"metrics.json")
        require(h(folder/"model.pt")==metrics["checkpoint_sha256"]==model["metrics"]["checkpoint_sha256"],
                "Weight file changed")
        for role in ("train","validation"):
            ids=metrics[role+"_runs"]
            phase=("runtime-" if metrics["runtime_only"] else "")+("training" if role=="train" else "validation")
            require(len(set(ids))==len(ids)==metrics[role+"_rows"] and
                    all(run_to_template[k] in splits[role] and obs[k]["phase"]==phase and
                        obs[k]["correct_timing" if metrics["runtime_only"] else "eligible_3d"]=="True"
                        for k in ids),"Split membership error")
        vals=data(folder/"validation.json")
        require(metrics["validation_runs"]==[v["run_id"] for v in vals],"Validation order error")
        for key,label in enumerate(metrics["labels"]):
            for field,variant in (("predicted","graph_sage"),("operator_counts","operator_ridge")):
                diffs=[]
                for v in vals:
                    actual=float(obs[v["run_id"]][label])
                    require(actual==v["actual"][key],"Validation label mismatch")
                    diffs.append(v[field][key]-actual)
                mae=statistics.mean(map(abs,diffs))
                rmse=math.sqrt(statistics.mean(err**2 for err in diffs))
                require(math.isclose(mae,metrics[variant][label]["mae"]) and
                        math.isclose(rmse,metrics[variant][label]["rmse"]),"Validation metrics mismatch")
    forecast_count=check_previews(results,summary,manifest,splits,graphs)
    online=check_online(root,full_rows,summary,csv_rows(tables/"curves.csv"),csv_rows(tables/"fronts.csv"),
                        {r["session"] for r in csv_rows(tables/"stops.csv")})
    capacity=check_capacity(root,summary,manifest)
    evaluated=(root/"evidence/m9/evaluation.json").exists()
    if evaluated:
        if __package__:
            from .derive import save_or_verify
        else:
            from derive import save_or_verify
        save_or_verify(root,True,verbose=False)
    return dict(status="PASS", files_hashed=verified,rows=len(rows),plans=len(graphs),
                separate_capacity_jobs=capacity,recomputed_descriptive_results=evaluated,
                forecast_candidates=forecast_count,meter_samples=meter_samples,**online,
                successful=audit["outcomes"].get("ok",0),test_submissions=submitted,
                energy_records=paired,checkpoints_checked=len(summary["models"]),
                scope="Saved SQL, decisions, outcomes, allocations, traces, prices, splits, plans, weights, validation errors, rankings, online decisions and metrics. No execution.")


if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    print(json.dumps(check(root),indent=2))
