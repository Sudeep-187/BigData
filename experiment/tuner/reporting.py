"""Rebuild analysis tables entirely from immutable raw measurements."""
from collections import Counter
from statistics import mean, median, stdev
from pathlib import Path
import json
import math
import os

from .common import CAPACITY, CFG, ROOT, RESULTS, save, read, dump, digest, utc
from .ledger import Ledger
from .plan import read_plan, directory
from .metrics import valid, pareto, roles, summarize_evaluation
from .resources import Config, rate
from .thermal import throttle_delta_ms

TABLES = RESULTS/"tables"


def flatten(rows):
    seen = {}
    measured = {}
    for row in rows:
        if row["phase"] in {"test","development"}:
            measured.setdefault(row["session"],[]).append(row)
    front_ids = {r["run_id"] for block in measured.values() for r in pareto(block)}
    for r in rows:
        dec = r["decision"]
        c = Config(*r["config"])
        s = r["session"]
        raw = RESULTS / "raw" / r["run_id"]
        seen[s] = seen.get(s,0.) + (r["cost_usd"] if r["status"]!="pending" else 0.)
        fields = ["run_id","session","attempt","method","phase","seed","family","template","split","split_id",
                  "version","scale","input_bytes","source_revision","graph_id","spark","decision_utc","start_utc",
                  "end_utc","runtime_s","cost_usd","energy_j","energy_error","domain","energy_required",
                  "status","reason","output_ok","rows","tasks","successful_jobs","planned_s","query_s",
                  "plan_time_s","application","returncode","timeout_s","observed_sha256","reference_sha256"]
        item = {k:r.get(k) for k in fields}
        item["scale"] = str(item["scale"])
        item.update(**c._asdict(),cores_total=c.cores,heap_total_gib=c.heap,
                    charged_usd=seen[s],currency=r["tariff"]["currency"],tariff=r["tariff"]["id"],
                    hourly_rate_usd=rate(c), actual=dump(r.get("actual",{})),
                    actual_executors=len(r["actual"]["executors"]) if r.get("actual") else None,
                    temperature_before_c=r["host"].get("package_c"),
                    temperature_after_c=r.get("after",{}).get("package_c"),
                    cooldown_s=dec.get("headroom",{}).get("cooldown_s"),
                    throttle_window_ms=throttle_delta_ms(r["host"],r.get("after",{})),
                    estimated_charge=bool(r.get("estimated_charge")),
                    decision_file=str((raw/"decision.json").relative_to(ROOT)),
                    machine=dump(r["machine"]), limits=dump(r["limits"]), resources=dump(r["cluster"]),
                    availability_gib=r["host"]["available_gib"], background_load=dump(r["host"]["load_average"]),
                    violation=bool(r.get("violations")),violations=",".join(r.get("violations",[])),
                    selection=dec.get("reason"), predicted=dump(dec.get("predicted")),optimizer_s=dec.get("overhead_s"),
                    correct_timing=bool(valid(r,False)), eligible_3d=bool(valid(r)),
                    pareto=r["run_id"] in front_ids, log_dir=str(raw.relative_to(ROOT)),
                    graph_file=str((directory(r["version"],r["template"])/"graph.json").relative_to(ROOT)),
                    energy_file=str((raw/"energy.json").relative_to(ROOT)))
        yield item


def write_table(name, rows, columns=()):
    import pandas as pd
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(columns))
    base = TABLES / name
    df.to_csv(base.with_suffix(".csv.partial"),index=False)
    df.to_parquet(base.with_suffix(".parquet.partial"),index=False)
    for ext in (".csv",".parquet"):
        os.replace(base.with_suffix(ext+".partial"),base.with_suffix(ext))
    return len(df)


def aggregates(trials):
    out=[]
    for phase in sorted({r["phase"] for r in trials}):
        rows=[r for r in trials if r["phase"]==phase and r["status"]!="pending"]
        good=[r for r in rows if r["correct_timing"]]
        energy=[r["energy_j"] for r in rows if r.get("energy_j") is not None]
        times=[r["runtime_s"] for r in good]
        out.append(dict(phase=phase,attempts=len(rows),correct=len(good),templates=len({r["template"] for r in rows}),
                        mean_correct_s=mean(times) if times else None,
                        median_correct_s=median(times) if times else None,
                        sample_sd_s=stdev(times) if len(times)>1 else None,
                        optimizer_s=sum(r["optimizer_s"] or 0 for r in rows),
                        total_measured_s=sum(r["runtime_s"] or 0 for r in rows),
                        total_cost_usd=sum(r["cost_usd"] for r in rows),measured_energy_count=len(energy),
                        total_energy_j=sum(energy) if rows and len(energy)==len(rows) else None,
                        violations=sum(r["violation"] for r in rows)))
    return out


def summaries_by_template(trials):
    """Empirical dispersion across configurations, not repeated-run uncertainty."""
    groups={}
    for r in trials:
        if r["status"]=="pending":
            continue
        key=(r["phase"],r["family"],r["template"],r["method"],r["seed"])
        groups.setdefault(key,[]).append(r)
    for (phase,family,name,method,seed),group in sorted(groups.items()):
        times=[r["runtime_s"] for r in group if r["correct_timing"]]
        yield dict(phase=phase,family=family,template=name,method=method,seed=seed,attempts=len(group),
                   correct=len(times),measured=sum(r["eligible_3d"] for r in group),
                   first_status=group[0]["status"],first_runtime_s=group[0]["runtime_s"],
                   min_s=min(times,default=None),mean_s=mean(times) if times else None,
                   median_s=median(times) if times else None,max_s=max(times,default=None),
                   sample_sd_s=stdev(times) if len(times)>1 else None,
                   violations=sum(r["violation"] for r in group),
                   violation_pct=100*sum(r["violation"] for r in group)/len(group),
                   total_cost_usd=sum(r["cost_usd"] for r in group))


def paired_summary(comparisons):
    """Summarize closed test sessions. One row per method, workload and quantity."""
    metrics=["first_runtime_s","first_cost_usd","first_energy_j","balanced_runtime_s","balanced_cost_usd",
             "balanced_energy_j","regret","hypervolume","violation_pct","cumulative_cost_usd","cumulative_energy_j"]
    blocks={}
    for item in comparisons:
        if item["reference_closed"]:
            blocks.setdefault((item["template"],item["method"]),[]).append(item)
    for (template,method),rows in sorted(blocks.items()):
        for metric in metrics:
            values=[r[metric] for r in rows if r.get(metric) is not None
                    and (not metric.startswith("first_") or r["first_eligible"])]
            yield dict(template=template,method=method,metric=metric,sessions=len(rows),n=len(values),
                       mean=mean(values) if values else None,median=median(values) if values else None,
                       sample_sd=stdev(values) if len(values)>1 else None)


def export():
    from benchmarks.generate import manifest
    m=manifest()
    TABLES.mkdir(parents=True,exist_ok=True)
    store=Ledger()
    with store.transaction():
        rows=store.rows()
        stops=[dict(r) for r in store.db.execute("select * from stops")]
        rejected=[dict(r) for r in store.db.execute("select * from rejections")]
    trials=list(flatten(rows))
    for row in trials:
        if row["status"]=="pending":
            continue
        raw=ROOT/row["log_dir"]
        observed={**read(raw/"decision.json"),**read(raw/"outcome.json")}
        if observed["version"]!=m["version"] or observed["run_id"]!=row["run_id"]:
            raise ValueError("Incorrect raw run linkage")
        if row["eligible_3d"] and not (raw/"energy.json").exists():
            raise ValueError("Missing energy trace")
    curves, summaries, fronts = summarize_evaluation(rows, {r["session"] for r in stops})
    graphs=[]
    for name,w in m["workloads"].items():
        meta,g=read_plan(m,name)
        meta = {**meta, "reference": dump(meta["reference"]), "job_ids": dump(meta["job_ids"])}
        graphs.append(dict(**meta,split=w["split"],family=w["family"],input_bytes=w["input_bytes"],
                           node_features=dump(g["nodes"]),dataflow_edges=dump(g["edges"]),
                           raw_plan=str((directory(m["version"],name)/"physical.txt").relative_to(ROOT))))
    phases=aggregates(trials)
    workloads=list(summaries_by_template(trials))
    summary=None
    if not CAPACITY:
        from .findings import build_summary
        summary = build_summary(rows, m, phases, workloads, summaries, graphs)
    counts={"runs":write_table("runs",trials,["run_id","status","runtime_s","energy_j","cost_usd"]),
            "graphs":write_table("graphs",graphs),"phases":write_table("phases",phases,["phase","attempts"]),
            "workloads":write_table("workloads",workloads,["template","phase","attempts"]),
            "variability":write_table("variability",list(paired_summary(summaries)),["template","method","metric","n"]),
            "curves":write_table("curves",curves,["session","attempt","regret","hypervolume"]),
            "comparisons":write_table("comparisons",summaries,["method","template","seed","balanced"]),
            "fronts":write_table("fronts",fronts,["run_id","session","runtime_s","cost_usd","energy_j"]),
            "stops":write_table("stops",stops,["id","session","time","reason"]),
            "rejections":write_table("rejections",rejected,["id","session","time","candidate","reason"])}
    if summary:
        from .results_note import study_note
        metrics = [{"checkpoint":kind, **r} for kind, model in summary["models"].items()
                   for r in model["breakdown"]]
        counts["validation"] = write_table("validation", metrics,
                                            ["checkpoint","template","model","objective","n","mae","rmse"])
        save(TABLES / "study.json", summary)
        note = TABLES / "results.md"
        staged = note.with_suffix(".md.partial")
        staged.write_text(study_note(summary, rejected, stops), encoding="utf-8")
        os.replace(staged, note)
    result=dict(created=utc(),version=m["version"],status=dict(Counter(r["status"] for r in rows)),
                table_rows=counts,three_objective_runs=sum(r["eligible_3d"] for r in trials),
                files={name+".parquet":digest(TABLES/(name+".parquet")) for name in counts},
                csv={name+".csv":digest(TABLES/(name+".csv")) for name in counts},
                study_sha256=digest(TABLES/"study.json") if summary else None,
                note_sha256=digest(TABLES/"results.md") if summary else None)
    save(TABLES/"index.json",result)
    print(result["status"],counts)
    return result


def print_status():
    from .energy import Package
    from .thermal import ac_connected, package_c
    state = "ready" if ac_connected() else "paused on battery, connect mains power"
    print("Power guard:",state,"| CPU package temperature (C):",package_c())
    try:
        device=Package()
        device.sample()
        print("RAPL available. Run ./bd08 energy for a timed access check.")
    except (OSError,ValueError) as exc:
        print("RAPL blocked:",exc)
    rows=Ledger().rows()
    for item in aggregates(list(flatten(rows))):
        print(item)
    print("In progress:",[r["run_id"] for r in rows if r["status"]=="pending"])
    if any(r["phase"].removeprefix("runtime-") in ("training","validation") for r in rows):
        from benchmarks.generate import manifest
        from .provenance import check_design
        m = manifest()
        for kind in ("runtime", "measured"):
            progress = check_design(rows, m, kind == "runtime")
            if progress:
                print(kind, "unreserved:", progress["remaining"], "next:", progress["next_slot"])
