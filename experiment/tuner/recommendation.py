"""Rank a registered workload or a trusted read-only SQL file, without collecting it."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from .common import CFG, RESULTS, ROOT, SPARK, key, read, save, utc
from .resources import Config, available_gib, feasible, spark_args


def submission_flags(values):
    return shlex.join(spark_args(Config(*values)))


def sql_plan(file, m):
    from .cluster import ready
    from .ledger import serial_lock
    path = Path(os.environ.get("BD08_INVOKED_FROM", ".")) / file
    query = path.read_text(encoding="utf-8-sig").strip()
    if not query:
        raise ValueError("The SQL file is empty")
    with serial_lock(), tempfile.TemporaryDirectory() as temp:
        ready(idle=True)
        request = Path(temp) / "request.json"
        result = Path(temp) / "plan.json"
        save(request, dict(query=query, version=m["version"]))
        command = [SPARK / "spark-submit", *spark_args(Config(*CFG["reference"])),
                   ROOT / "scripts/query_plan.py", request, result]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if proc.returncode or not result.exists():
            raise ValueError("SQL planning failed. " + (proc.stderr or proc.stdout)[-1400:])
        plan = read(result)
    if plan["job_ids"] or plan["graph_id"] != key(plan["graph"]):
        raise ValueError("Expected a valid action-free plan")
    return plan


def display(workload, runtime_only):
    from benchmarks.generate import verify
    from .model import recommend, recommend_graph
    from .online import latest_model
    m = verify()
    if runtime_only or (RESULTS / "models/measured/latest.json").is_file():
        folder = latest_model(runtime_only)
    else:
        folder = ROOT.parent / "results/model"
    if workload.lower().endswith(".sql"):
        plan = sql_plan(workload, m)
        name = "sql-" + plan["sql_sha256"][:16]
        m["workloads"][name] = plan["workload"]
        prediction = recommend_graph(folder, m, name, feasible(available_gib()), plan, plan["graph"],
                                     runtime_only=runtime_only)
        prediction.update(sql_sha256=plan["sql_sha256"], tables=plan["workload"]["tables"],
                          input_bytes=plan["workload"]["input_bytes"], job_ids=plan["job_ids"])
    else:
        name = workload
        if name not in m["workloads"]:
            raise ValueError("Expected a registered template or a .sql file")
        prediction = recommend(folder, m, name, feasible(available_gib()), runtime_only=runtime_only)
    flags = submission_flags(prediction["initial"])
    prediction["spark_submit_flags"] = flags
    path = RESULTS / "rankings" / (name + "-" + utc().replace(":", "-") + ".json")
    save(path, prediction, exclusive=True)
    print("Prediction only. The query was not executed.")
    for label, value in zip(prediction["objectives"], prediction["predicted"], strict=True):
        print(f"  {label} = {value:.7g}")
    print("Ranking saved to", path)
    print("Append the application path to this spark-submit command")
    print("spark-submit", flags)
