"""Audit executor registration, task completion and SQL result collection."""
import json
from .common import read


def audit(folder):
    app = read(folder / "application.json")
    a = read(folder / "allocation.json")
    b = read(folder / "allocation_end.json")
    if not a["valid"] or a["executors"] != b["executors"] or not b["valid"]:
        raise ValueError("Invalid runtime allocation")
    ids, tasks, jobs, completed = set(), 0, 0, False
    changes = []
    eventfile = folder / "events" / app["application"]
    with eventfile.open() as f:
        for line in f:
            row = json.loads(line)
            kind = row["Event"]
            if kind == "SparkListenerExecutorAdded":
                ids.add(row["Executor ID"])
            elif kind == "SparkListenerExecutorRemoved":
                changes.append(row["Executor ID"])
            elif kind == "SparkListenerTaskEnd" and row["Task End Reason"]["Reason"] == "Success":
                tasks += 1
            elif kind == "SparkListenerJobEnd" and row["Job Result"]["Result"] == "JobSucceeded":
                jobs += 1
            elif kind == "SparkListenerApplicationEnd":
                completed = True
    if changes or ids != set(a["executors"]):
        raise ValueError("Executor allocation changed during application")
    if not (tasks and jobs and completed and app["job_ids"]):
        raise ValueError("No completed jobs or tasks")
    return dict(actual=a, tasks=tasks, successful_jobs=jobs, **app)
