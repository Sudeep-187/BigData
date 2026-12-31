"""Extract durations from the original logs without copying paths or machine details."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from review import rows


def extract(raw):
    for trial in rows("trials"):
        if trial["status"] != "ok":
            continue
        folder = raw / trial["run_id"]
        app = json.loads((folder / "application.json").read_bytes())
        outcome = json.loads((folder / "outcome.json").read_bytes())
        if (outcome["application"] != app["application"] or outcome["status"] != "ok"
                or float(trial["runtime_s"]) != outcome["runtime_s"]
                or outcome["query_s"] != app["query_s"] or outcome["planned_s"] != app["planned_s"]):
            raise ValueError(f"Inconsistent log for {trial['run_id']}")
        with (folder / "events" / app["application"]).open("rb") as f:
            end, = (json.loads(line)["Timestamp"] for line in f if b'"SparkListenerApplicationEnd"' in line)
        yield dict(run_id=trial["run_id"], planned_s=app["planned_s"], query_s=app["query_s"],
                   to_app_end_s=round(end / 1000 - datetime.fromisoformat(trial["start_utc"]).timestamp(), 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(extract(args.raw))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
