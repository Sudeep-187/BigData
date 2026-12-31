"""Invoke the pinned FGCS runner in isolation. It never starts remote jobs."""
from collections import Counter
import json
import os
import subprocess
from pathlib import Path
from tuner.common import ROOT, CFG, RESULTS, WORK, key, read, save, digest, utc
from tuner.metrics import valid
from tuner.resources import Config
from tuner.ledger import Halt

# Task fields in the order of the published 25-metric records.
FIELDS = (
    "Result Size", "Memory Bytes Spilled", "Disk Bytes Spilled",
    "Shuffle Read Metrics/Remote Blocks Fetched","Shuffle Read Metrics/Local Blocks Fetched",
    "Shuffle Read Metrics/Remote Bytes Read","Shuffle Read Metrics/Remote Bytes Read To Disk",
    "Shuffle Read Metrics/Local Bytes Read","Shuffle Read Metrics/Total Records Read",
    "Shuffle Write Metrics/Shuffle Bytes Written","Shuffle Write Metrics/Shuffle Records Written",
    "Input Metrics/Bytes Read","Input Metrics/Records Read","Output Metrics/Bytes Written",
    "Output Metrics/Records Written","Executor Deserialize Time","Executor Deserialize CPU Time",
    "Executor Run Time","Executor CPU Time","JVM GC Time","Result Serialization Time",
    "Shuffle Write Metrics/Shuffle Write Time","Shuffle Read Metrics/Fetch Wait Time","Peak Execution Memory"
)


def task_fields(data):
    values = []
    for path in FIELDS:
        cell = data
        for k in path.split("/"):
            cell = cell[k]
        values.append(cell)
    return values


def describe(row):
    """Adapt missing event parser via documented sorted task profiles, never impute a target."""
    import numpy as np
    if row["config"][4] or not valid(row,False):
        raise ValueError("FGCS descriptors require successful AQE-off observations")
    event_path = RESULTS / "raw"/row["run_id"]/"events"/row["application"]
    cached = RESULTS/"fgcs"/"descriptors"/(row["run_id"]+".json")
    if cached.is_file():
        entry = read(cached)
        if entry["event_sha256"] != digest(event_path):
            raise ValueError("Event log changed")
        return entry["descriptor"]
    matrix = []
    tasks = Counter()
    with event_path.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["Event"]=="SparkListenerTaskEnd" and event["Task End Reason"]["Reason"]=="Success":
                matrix.append(task_fields(event["Task Metrics"]))
                tasks[event["Stage ID"]] += 1
    if not matrix:
        raise Halt("Missing successful Spark tasks")
    profiles = np.asarray(matrix,dtype=np.float64).T.tolist() + [list(tasks.values())]
    vector = []
    for values in profiles:
        y = np.sort(np.asarray(values,dtype=np.float64))[::-1]
        y /= max(1.,float(y.max()))
        x = np.linspace(0.,1.,len(y))
        # Fit only identifiable terms for very small stages.
        coeff = np.polyfit(x,y,min(2,len(y)-1))
        vector.extend([0.] * (3 - len(coeff)) + coeff.tolist())
        vector.append(float(np.abs(np.polyval(coeff,x)-y).mean()))
    n,c,m,p,a = row["config"]
    desc = dict(_id=row["run_id"],app_name=row["template"],app_benchmark_workload=row["template"],
                app_benchmark_data_size="small",time_execution=row["runtime_s"],
                dataset_size=int(sum(profiles[11])),vector_metrics_garralda=vector,vector_metrics_yoro=[],
                environment=dict(driver_cores=1,driver_memory_gb=1,dynamic_allocation=False,executor_cores=c,
                                 executor_instances=n,executor_memory_gb=m,sql_adaptive=False,
                                 sql_shuffle_partitions=p,task_cpus=1))
    save(cached,dict(event_sha256=digest(event_path),descriptor=desc),exclusive=True)
    return desc


def suggest(history,pool,source,seed,*,runtime_only=False):
    pool = [c for c in pool if not c.a]
    if not pool:
        raise Halt("FGCS AQE-off space exhausted")
    if not history:
        initial=Config(*CFG["reference"])
        if initial not in pool:
            raise Halt("FGCS characterization configuration unavailable")
        return initial,dict(reason="FGCS initial measured characterization",fgcs_candidates=[list(c) for c in pool])
    if len({r["session"] for r in history})!=1 or any(r["method"]!="fgcs" for r in history):
        raise ValueError("Invalid FGCS session")
    if not valid(history[0],not runtime_only):
        raise Halt("FGCS has no valid initial descriptor. No out-of-budget retry.")
    name=history[0]["template"]
    phase="runtime-training" if runtime_only else "training"
    train=[r for r in source if r["phase"]==phase and r["split"]=="train" and r["template"]!=name
           and r["version"]==history[0]["version"] and valid(r, not runtime_only) and not r["config"][4]]
    if len(train)<8:
        raise Halt("Insufficient disjoint FGCS training history")
    target = [r for r in history if valid(r,not runtime_only)]
    path=RESULTS/"fgcs"/"decisions"/(utc().replace(":","-")+"-"+key(history[0]["session"])[:8])
    path.mkdir(parents=True)
    candidates=[r["decision"]["fgcs_candidates"] for r in target[1:]] + [[list(c) for c in pool]]
    package=dict(seed=seed,source=[describe(r) for r in train],observed=[describe(r) for r in target],
                 candidates=candidates,revision=(ROOT/"evidence/m4/revision.txt").read_text().strip())
    save(path/"inputs.json",package,exclusive=True)
    fg=WORK/"fgcs"
    code=ROOT/"baselines/fgcs"
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[fg,fg/"src",fg/"src_resources",code])),
             PYTHONHASHSEED="0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             FGCS_OUTPUT=str(path/"replay.jsonl"))
    with (path/"runner.log").open("x") as f:
        proc=subprocess.run([ROOT/".venv-fgcs/bin/python","-B","-u",code/"local_runner.py",path],env=env,
                            cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    if proc.returncode:
        raise Halt(f"Original FGCS runner failed. Inspect {path/'runner.log'}")
    out=read(path/"suggestion.json")
    candidate=Config(*out["controls"])
    if candidate not in pool:
        raise Halt("FGCS returned an out-of-pool point")
    return candidate,dict(reason="FGCS adaptive ILS–TS–BO, laptop adapter",source_count=len(train),
                          replayed=[r["run_id"] for r in target],evidence=str(path.relative_to(ROOT)),
                          fgcs_candidates=candidates[-1])
