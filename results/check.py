"""Recompute the submitted comparisons using only Python 3.11+ and saved observations."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "experiment"))
from report.independent import check_trace, require
from tuner.common import CFG, read
from tuner.metrics import summarize_evaluation
from tuner.resources import Config, cost


def table(name):
    with (HERE / "data" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, filename, key):
    saved = table(filename)
    expected = {row[key]: row for row in saved}
    require(len(actual) == len(expected) == len(saved), "Unexpected count in " + filename)
    require({r[key] for r in actual} == set(expected), "Missing record in " + filename)
    for row in actual:
        for field, value in row.items():
            text = expected[row[key]][field]
            matches = (math.isclose(float(text), value, abs_tol=1e-12)
                       if isinstance(value, float) else text == ("" if value is None else str(value)))
            require(matches, f"Mismatch in {filename} for {row[key]} / {field}")


def main():
    model = read(HERE / "model/metrics.json")
    digest = hashlib.sha256((HERE / "model/model.pt").read_bytes()).hexdigest()
    require(digest == model["checkpoint_sha256"], "Checkpoint changed")
    plans = {r["template"]: r for r in table("plans.csv")}
    trials = table("trials.csv")
    require(len(plans) == 22 and len(trials) == 550, "Incomplete study")
    for phase, split in (("training", "train"), ("validation", "validation")):
        ids = [r["run_id"] for r in trials if r["phase"] == phase and r["eligible_3d"] == "True"]
        require(ids == model[split + "_runs"], "Unexpected model inputs")
    tests = []
    for r in trials:
        plan = plans[r["template"]]
        require(plan["graph_id"] == r["graph_id"], "Plan mismatch")
        require((r["phase"] == "test") == (plan["split"] == "test"), "Split mismatch")
        if r["phase"] != "test":
            continue
        for k in ("runtime_s", "cost_usd", "energy_j"):
            r[k] = float(r[k])
        r["attempt"], r["seed"] = int(r["attempt"]), int(r["seed"])
        r["output_ok"] = r["output_ok"] == "True"
        r["violations"] = r["violations"].split(",") if r["violations"] else []
        config = Config(*(int(r[k]) for k in "ncmp"), r["a"] == "True")
        require(not config.rejection() and math.isclose(cost(config, r["runtime_s"]), r["cost_usd"]),
                "Invalid allocation or price")
        tests.append(r)
    curves, sessions, fronts = summarize_evaluation(tests, set())
    require(len(tests) == 204 and len(sessions) == 24, "Incomplete evaluation")
    compare(curves, "curves.csv", "run_id")
    compare(sessions, "comparisons.csv", "session")
    full = [r for r in sessions if r["method"] == "full"]
    print("Query         Trial    Time (s)    Price (USD)    Energy (J)")
    for r in full:
        print(f"{r['template']:14} {r['balanced_attempt']:4} {r['balanced_runtime_s']:11.3f}"
              f" {r['balanced_cost_usd']:14.6f} {r['balanced_energy_j']:13.2f}")
    print("Mean per-query changes against Spark defaults")
    for metric in ("runtime_s", "cost_usd", "energy_j"):
        delta = mean(r["balanced_" + metric + "_vs_default_pct"] for r in full)
        print(f"  {metric:12} {delta:+.2f}%")
    selected = next(s["balanced"] for s in full if s["template"] == "tpcds-62")
    row = next(r for r in tests if r["run_id"] == selected)
    samples = check_trace(dict(row, limits=CFG["limits"]), read(HERE / "example/energy.json"))
    print(f"Q62 energy verified from {samples} readings. {len(fronts)} Pareto points across sessions.")
    print("PASS  |  204 test trials and 24 method comparisons match the saved tables.")


if __name__ == "__main__":
    main()
