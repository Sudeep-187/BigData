"""Export or verify the separate timing replication. No joules are imputed."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment"))
from tuner.common import CFG, read, save
from tuner.events import audit
from tuner.replicate import schedule, SEEDS
from tuner.resources import Config, cost
from tuner.validation import verify_output

VERSION = read(HERE / "model/metrics.json")["version"]
ROLES = ("default", "fixed", "selected", "fgcs_off", "selected_off")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(raw, output):
    from benchmarks.generate import verify
    m = verify()
    protocol = read(raw / "protocol.json")
    jobs = list(schedule(VERSION))
    require(protocol["jobs"] == jobs and m["version"] == VERSION, "Protocol mismatch")
    records = []
    for i, job in enumerate(jobs, 1):
        path = raw / f"{i:03}"
        spec = read(path / "decision.json")
        outcome = read(path / "outcome.json")
        require(all(spec[k] == v for k, v in job.items()), f"Changed job {i}")
        for check in (read(path / "timing.json"), audit(path), verify_output(m, job["template"], path)):
            require(all(outcome[k] == v for k, v in check.items()), f"Invalid evidence {i}")
        require(outcome["returncode"] == 0 and not outcome["timeout"] and outcome["output_ok"]
                and outcome["energy_j"] is None, f"Invalid outcome {i}")
        with (path / "events" / outcome["application"]).open("rb") as f:
            end, = (read_event(line) for line in f if b'"SparkListenerApplicationEnd"' in line)
        start = datetime.fromisoformat(spec["start_utc"]).timestamp()
        records.append(dict(block=spec["block"], order_seed=spec["order_seed"], template=spec["template"],
            roles="|".join(spec["roles"]), **dict(zip("ncmpa", spec["config"])), run_id=spec["run_id"],
            start_utc=spec["start_utc"], to_app_end_s=round(end / 1000 - start, 6),
            **{k: outcome[k] for k in ("end_utc", "runtime_s", "planned_s", "query_s", "cost_usd",
                                       "energy_j", "rows", "output_ok", "tasks", "successful_jobs",
                                       "observed_sha256", "reference_sha256")}))
    output.mkdir(exist_ok=True, parents=True)
    with (output / "replication.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    save(output / "replication-host.json", {k: v for k, v in protocol.items() if k != "jobs"} |
         dict(version=VERSION, measurements=len(records), energy_available=False))


def read_event(line):
    import json
    return json.loads(line)["Timestamp"]


def check(folder):
    meta = read(folder / "replication-host.json")
    with (folder / "replication.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    require(meta["measurements"] == len(records) == 90 and meta["version"] == VERSION
            and meta["tariff"] == CFG["tariff"] and meta["spark"] == CFG["spark_version"]
            and meta["energy_available"] is False, "Wrong protocol or environment")
    with (HERE / "data/trials.csv").open(newline="") as f:
        counts = {r["template"]: int(float(r["rows"])) for r in csv.DictReader(f) if r["phase"] == "test"}
    seen, reference, groups = set(), {}, defaultdict(list)
    last = None
    for job, r in zip(schedule(VERSION), records, strict=True):
        q = job["template"]
        c = Config(*job["config"])
        rid = r["run_id"]
        require(r["template"] == q and int(r["order_seed"]) == job["order_seed"]
                and int(r["block"]) == job["block"] and r["roles"].split("|") == job["roles"]
                and [r[k] for k in "ncmpa"] == list(map(str, c)), "Misassigned job " + rid)
        start, end = (datetime.fromisoformat(r[k]) for k in ("start_utc", "end_utc"))
        runtime = float(r["runtime_s"])
        require(0 < runtime <= CFG["limits"]["timeout_s"] and (last is None or last <= start)
                and abs((end - start).total_seconds() - runtime) < 1, "Timing or overlap " + rid)
        last = end
        require(0 < float(r["query_s"]) < runtime and 0 < float(r["planned_s"]) < runtime
                and float(r["query_s"]) + float(r["planned_s"]) <= runtime
                and 0 < float(r["to_app_end_s"]) < runtime, "Invalid duration " + rid)
        require(rid not in seen and len(rid) == 32 and r["output_ok"] == "True"
                and int(r["rows"]) == counts[q] and int(r["tasks"]) > 0 and int(r["successful_jobs"]) > 0
                and len(r["observed_sha256"]) == len(r["reference_sha256"]) == 64
                and reference.setdefault(q, r["reference_sha256"]) == r["reference_sha256"]
                and r["energy_j"] == "" and math.isclose(float(r["cost_usd"]), cost(c, runtime)),
                "Invalid evidence " + rid)
        seen.add(rid)
        for role in job["roles"]:
            groups[q, role].append(r)
    require(len(groups) == 20 and all(len(g) == len(SEEDS) for g in groups.values()), "Incomplete blocks")
    return groups


def report(groups):
    cols = ("runtime_s", "query_s", "cost_usd")
    values = {}
    for (q, role), runs in sorted(groups.items()):
        times = [float(r["runtime_s"]) for r in runs]
        means = [mean(float(r[k]) for r in runs) for k in cols]
        values[q, role] = means
        print(f"{q:<14} {role:<14} {means[0]:7.3f} ± {stdev(times):.3f} s "
              f"median {median(times):7.3f} s  collect {means[1]:.3f} s  USD {means[2]:.7f}")
    queries = sorted({q for q, _ in groups})
    for method, ref in (("selected", "default"), ("fixed", "default"), ("selected_off", "fgcs_off")):
        deltas = []
        for q in queries:
            changes = [100 * (x/y - 1) for x, y in zip(values[q, method], values[q, ref])]
            print(q, method, "vs", ref, " ".join(f"{v:+.2f}%" for v in changes))
            deltas.append(changes)
        print("Mean", method, "vs", ref, " ".join(f"{mean(v):+.2f}%" for v in zip(*deltas)))
    print("PASS | 90 fresh applications. Five randomized blocks. No new energy readings.")


def check_capacity(path):
    data = read(path)
    audit_info = data["audit"]
    require(data["scale_factor"] == 16 and data["split"] == "train" and data["bytes"] > 0
            and data["lineitem_rows"] > 0 and audit_info["outcomes"] == {"ok": 3}
            and not audit_info["pending"] and audit_info["test_submissions"] == 0,
            "Unexpected capacity audit")
    config = {"tpch-06": CFG["reference"], "tpch-03": [2, 2, 1, 32, True], "tpch-01": CFG["reference"]}
    require(len(data["templates"]) == 3 and {r["template"] for r in data["templates"]} == set(config)
            and len({r["run_id"] for r in data["templates"]}) == 3, "Unexpected capacity queries")
    for r in data["templates"]:
        require(r["config"] == config[r["template"]] and r["output_ok"] and r["status"] == "ok"
                and not r["violations"] and r["rows"] > 0 and r["energy_j"] is None
                and 0 < r["input_bytes"] <= data["bytes"]
                and 0 < r["query_s"] < r["query_s"] + r["planned_s"] <= r["runtime_s"] <= CFG["limits"]["deadline_s"]
                and math.isclose(cost(Config(*r["config"]), r["runtime_s"]), r["cost_usd"]),
                "Invalid SF16 result " + r["template"])
    print("PASS | Three audited TPC-H SF16 development runs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--export", type=Path, help="Path to the raw experiment/results/replication folder")
    cli.add_argument("--folder", type=Path, default=HERE / "data", help="Location of compact tables")
    args = cli.parse_args()
    if args.export:
        if args.folder.resolve() == (HERE / "data").resolve():
            cli.error("Choose a separate --folder for new measurements")
        export(args.export, args.folder)
    report(check(args.folder))
    if args.folder.resolve() == (HERE / "data").resolve():
        check_capacity(args.folder / "capacity-sf16.json")
