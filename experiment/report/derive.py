"""Descriptive comparisons for presentations, derived only after formal evaluation.

This module has no dependency on Spark or the optimizer. Summaries are stratified by
seed. There is no interpolation between attempts and no pooled multi-session search.
"""
from collections import Counter, defaultdict
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import statistics as stats


ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ("runtime_s","cost_usd","energy_j")
ROLES = ("fastest","cheapest","lowest_energy","balanced")


def read(f):
    return json.loads(f.read_text())


def read_csv(f):
    with f.open(newline="") as fp:
        return list(csv.DictReader(fp))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def content_digest(record,time_field):
    # Rerunning audit/export on an unchanged ledger updates only their publication times.
    stable={k:v for k,v in record.items() if k!=time_field}
    return sha256(json.dumps(stable,sort_keys=True,allow_nan=False,ensure_ascii=False).encode()).hexdigest()


def require(expr, reason):
    if not expr:
        raise ValueError(reason)


def describe(items):
    values=[float(s) for s in items if s is not None and s!=""]
    if not values:
        return dict(n=0,mean=None,median=None,minimum=None,maximum=None,sample_sd=None)
    require(all(map(math.isfinite,values)), "Expected finite observations")
    return dict(n=len(values),mean=stats.mean(values),median=stats.median(values),
                minimum=min(values),maximum=max(values),sample_sd=stats.stdev(values) if len(values)>1 else None)


def winners(block,field):
    presented={name:rec[field] for name,rec in block.items() if rec.get(field) is not None}
    if not presented:
        return []
    best=(max if field=="hypervolume" else min)(presented.values())
    return [key for key,val in presented.items() if math.isclose(val,best,rel_tol=0.,abs_tol=1e-12)]


def method_summary(records):
    """Each element represents one closed method on one template and one seed."""
    require(records and len({(s["method"],s["seed"]) for s in records})==1
            and len({s["template"] for s in records})==len(records)
            and all(s["reference_closed"] and s["session_closed"] for s in records),
            "Expected closed, distinct workload sessions for one method and seed")
    attempts=sum(s["attempt"] for s in records)
    bad=sum(s["violations"] for s in records)
    output=dict(method=records[0]["method"],seed=records[0]["seed"],sessions=len(records),
          valid_first=sum(s["first_eligible"] for s in records),
          selected_jobs=sum(s["balanced"] is not None for s in records),
          attempts=attempts,violations=bad,violation_pct=100*bad/attempts,
          failed=sum(s["failures"] for s in records),incorrect=sum(s["incorrect"] for s in records),
          measured=sum(s["measured_jobs"] for s in records),
          tuning_usd=sum(s["cumulative_cost_usd"] for s in records),
          tuning_j=sum(s["cumulative_energy_j"] for s in records)
            if all(s["cumulative_energy_j"] is not None for s in records) else None)
    fields=["regret","hypervolume","front_size","balanced_attempt","cumulative_cost_usd","cumulative_energy_j"]
    for stage in ("first","balanced"):
        for metric in OBJECTIVES:
            k=stage+"_"+metric
            fields.extend([k,k+"_vs_default_pct"])
    for k in fields:
        vals=[s[k] for s in records if s[k] is not None and (not k.startswith("first_") or s["first_eligible"])]
        output[k]=describe(vals)
        if k.endswith("_vs_default_pct"):
            output[k].update(lower=sum(v<-1e-12 for v in vals),higher=sum(v>1e-12 for v in vals),
                             equal=sum(abs(v)<=1e-12 for v in vals))
    return output


def aggregate_steps(curves):
    groups=defaultdict(list)
    for r in curves:
        groups[(int(r["seed"]),r["method"],int(r["attempt"]))].append(r)
    for (seed,method,attempt),block in sorted(groups.items()):
        require(len({r["template"] for r in block})==len(block), "Repeated job in a trial number")
        for metric in ("regret","hypervolume","violation_pct","cumulative_cost_usd","cumulative_energy_j"):
            yield dict(seed=seed,method=method,attempt=attempt,available_sessions=len(block),
                       metric=metric,**describe(r[metric] for r in block))


def as_controls(row):
    return [int(row[k]) for k in ("n","c","m","p")]+[row["a"]=="True"]


def raw_runs(root, exported):
    for r in exported:
        f=root/"results/raw"/r["run_id"]
        yield {**read(f/"decision.json"),**read(f/"outcome.json")}


def develop(root,exported):
    groups=defaultdict(list)
    for row in raw_runs(root,[r for r in exported if r["phase"]=="development" and r["energy_required"]=="True"]):
        groups[row["session"]].append(row)
    out=[]
    for sid,rows in sorted(groups.items()):
        matches=[s for s in (root/"results/sessions").glob("*.json") if read(s)["session"]==sid]
        require(len(matches)==1,"Missing development summary "+sid)
        detail=read(matches[0])
        require(len(rows)==detail["attempts"]<=10,"Development session count differs")
        out.append(dict(session=sid,method=rows[0]["method"],template=rows[0]["template"],
            attempts=len(rows),eligible=detail["valid_count"],front=detail["measured_front"],choices=detail["choices"],
            violations=sum(bool(r.get("violations")) for r in rows),
            rules=dict(Counter(r["decision"]["reason"] for r in rows)),
            spent_usd=sum(r["cost_usd"] for r in rows),
            total_j=sum(r["energy_j"] for r in rows) if all(r.get("energy_j") is not None for r in rows) else None,
            steps=[dict(trial=r["attempt"],run_id=r["run_id"],config=r["config"],status=r["status"],
                        runtime_s=r.get("runtime_s"),cost_usd=r["cost_usd"],energy_j=r.get("energy_j"),
                        rule=r["decision"]["reason"],decision_s=r["decision"]["overhead_s"]) for r in rows]))
    return out


def choice_rows(comparison, by_id):
    for role in ROLES:
        uid=comparison[role]
        if uid is None:
            continue
        row=by_id[uid]
        require(row["session"]==comparison["session"] and row["eligible_3d"]=="True" and row["pareto"]=="True",
                "Choice is outside its measured front")
        yield dict(template=row["template"],seed=int(row["seed"]),method=row["method"],role=role,
                   trial=int(row["attempt"]),run_id=uid,**dict(zip("ncmpa",as_controls(row),strict=True)),
                   **{k:float(row[k]) for k in OBJECTIVES})


def visible_first(root,comparison,by_id):
    """Retain the prediction even in the case of an unsuccessful first application."""
    row=by_id[comparison["first_run"]]
    decision=read(root/row["decision_file"])
    pre=read(root/decision["decision"]["pre_run_forecast"])
    require(pre["initial"]==as_controls(row) and not pre["runtime_only"] and pre["decision_time"]<=row["decision_utc"]
            and pre["graph_id"]==row["graph_id"] and pre["objectives"]==list(OBJECTIVES),
            "Incorrect frozen recommendation")
    output=dict(template=row["template"],seed=int(row["seed"]),run_id=row["run_id"],status=row["status"],
        candidates=len(pre["predictions"]),predicted_front=sum(p["front"] for p in pre["predictions"]),
        plan_s=float(row["plan_time_s"]),inference_s=pre["inference_s"],decision_s=float(row["optimizer_s"]),
        forecast_utc=pre["decision_time"],decision_utc=row["decision_utc"],**dict(zip("ncmpa",as_controls(row),strict=True)))
    for k,value in zip(OBJECTIVES,pre["predicted"],strict=True):
        output["predicted_"+k]=value
        actual=comparison["first_"+k] if comparison["first_eligible"] else None
        output["observed_"+k]=actual
        output["error_"+k]=value-actual if actual is not None else None
        output[k+"_vs_default_pct"]=comparison["first_"+k+"_vs_default_pct"]
    return output


def derive(root):
    results=root/"results"
    tables=results/"tables"
    info=read(tables/"study.json")
    index=read(tables/"index.json")
    audit=read(results/"audit.json")
    cfg=info["config"]
    splits=read(root/"config/splits.json")
    verify=read(results/"protocol.json")
    require(cfg==verify["config"] and splits==verify["split"] and verify["version"]==info["version"]
            and index["study_sha256"]==digest(tables/"study.json") and not info["counts"]["pending"]
            and not audit["pending"] and audit["completed"]==info["counts"]["closed"]
            and audit["test_submissions"]==info["counts"]["tests"]
            and audit["offline_designs"]["measured"]["complete"] and "measured" in audit["models"],
            "Requires an audited paired study with a frozen protocol")
    for path,want in index["csv"].items():
        require(digest(tables/path)==want,"Changed CSV file "+path)
    runs=read_csv(tables/"runs.csv")
    by_id={r["run_id"]:r for r in runs}
    methods=cfg["evaluation"]["methods"]
    slots={(name,seed,method) for name in splits["test"] for seed in cfg["seeds"] for method in methods}
    records={(s["template"],s["seed"],s["method"]):s for s in info["comparisons"]}
    require(slots==set(records) and len(records)==len(info["comparisons"])
            and all(r["reference_closed"] and r["session_closed"] for r in records.values()),
            "Results are withheld until every registered method closes")
    tests=[r for r in runs if r["phase"]=="test"]
    trajectories=read_csv(tables/"curves.csv")
    require({r["run_id"] for r in tests}=={r["run_id"] for r in trajectories}
            and len(tests)==len(trajectories)==audit["test_submissions"],"Curve coverage mismatch")
    winners_by_job=[]
    first=[]
    choices=[]
    method_rows=[]
    summary=[]
    for seed in cfg["seeds"]:
        for name in splits["test"]:
            block={m:records[name,seed,m] for m in methods}
            results_by_job={key:winners(block,key) for key in (
                "regret","hypervolume","balanced_runtime_s","balanced_cost_usd","balanced_energy_j")}
            winners_by_job.append(dict(template=name,seed=seed,**results_by_job))
            first.append(visible_first(root,block["full"],by_id))
            for rec in block.values():
                choices.extend(choice_rows(rec,by_id))
        for method in methods:
            a=method_summary([records[name,seed,method] for name in splits["test"]])
            method_runs=[r for r in tests if int(r["seed"])==seed and r["method"]==method]
            a["decision_s"]=describe(r["optimizer_s"] for r in method_runs)
            a["decision_s_total"]=sum(float(r["optimizer_s"]) for r in method_runs)
            a["rules"]=dict(Counter(r["selection"] for r in method_runs))
            summary.append(a)
            for label,values in a.items():
                if isinstance(values,dict) and "n" in values:
                    fields={k:values.get(k) for k in ("n","mean","median","minimum","maximum","sample_sd","lower","equal","higher")}
                    method_rows.append(dict(method=method,seed=seed,metric=label,**fields))
    study=dict(study_content_sha256=content_digest(info,"created"),audit_content_sha256=content_digest(audit,"checked_at"),
        protocol_sha256=digest(results/"protocol.json"),templates=splits["test"],seeds=cfg["seeds"],
        scope="Descriptive variation across held-out workloads within one seed. No extrapolation to missing trials or independent repeat runs.",
        summaries=summary,winners=winners_by_job,first_choices=first,development=develop(root,runs),
        safety=dict(submitted=len(tests),eligible=sum(r["eligible_3d"]=="True" for r in tests),
                    violations=sum(r["violation"]=="True" for r in tests),status=dict(Counter(r["status"] for r in tests)),
                    rejected=sum(r["session"].startswith("test/") for r in read_csv(tables/"rejections.csv")),
                    early_stops=sum(r["session"].startswith("test/") for r in read_csv(tables/"stops.csv"))))
    return study,{"method-summary.csv":method_rows,"trial-summary.csv":list(aggregate_steps(trajectories)),
                  "first-choices.csv":first,"selected-settings.csv":choices}


def render(study, data):
    yield "evaluation.json",json.dumps(study,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n"
    for name,rows in data.items():
        buf=StringIO()
        if not rows:
            require(name=="selected-settings.csv","No values in "+name)
            fields=["template","seed","method","role","trial","run_id",*"ncmpa",*OBJECTIVES]
        else:
            fields=list(rows[0])
        writer=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield name,buf.getvalue()


def save_or_verify(root,check_only,verbose=True):
    study,tables=derive(root)
    folder=root/"evidence/m9"
    if not check_only:
        folder.mkdir(parents=True,exist_ok=True)
    for name,value in render(study,tables):
        file=folder/name
        if check_only:
            require(file.read_text()==value,"Recomputed analysis differs for "+name)
        else:
            temp=file.with_suffix(file.suffix+".partial")
            temp.write_text(value)
            temp.replace(file)
    if verbose:
        print("Descriptive study checks passed",study["safety"],{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,default=ROOT,nargs="?")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    save_or_verify(args.root.resolve(),args.check)
