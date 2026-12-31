"""Reproduce model errors using public inputs. Optional refits never update the checkpoint."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from review import HERE, rows, config
sys.path.insert(0, str(HERE.parent / "experiment"))
from tuner.common import read, key
from tuner.dataset import Example
from tuner.model import (operator_baseline, load_model, predict_pool, train_model, errors)
from tuner.resources import Config, feasible

LABELS = ("runtime_s", "energy_j")
SEEDS = (24017, 24043, 24101)


def inputs():
    tables = read(HERE / "data/plan-tables.json")
    plans = {r["template"]: r for r in rows("plans")}
    graphs = {q: dict(nodes=json.loads(r["node_features"]), edges=json.loads(r["dataflow_edges"]))
              for q, r in plans.items()}
    metrics = read(HERE / "model/metrics.json")
    meta = {q: dict(split=r["split"], input_bytes=int(r["input_bytes"]), tables=tables[q])
            for q, r in plans.items()}
    manifest = dict(workloads=meta, split_id=metrics["split_id"], version=metrics["version"])
    by_phase = {"training": [], "validation": [], "test": []}
    for r in rows("trials"):
        if r["phase"] not in by_phase or r["eligible_3d"] != "True":
            continue
        q = r["template"]
        if (key(graphs[q]) != r["graph_id"] or r["version"] != manifest["version"]
                or meta[q]["split"] != {"training":"train"}.get(r["phase"], r["phase"])):
            raise ValueError("Invalid trial to plan join")
        by_phase[r["phase"]].append(Example(q, r["run_id"], Config(*config(r)),
            math.log1p(meta[q]["input_bytes"]), len(tables[q]), tuple(float(r[k]) for k in LABELS)))
    for phase, split in (("training", "train"), ("validation", "validation")):
        if [x.run_id for x in by_phase[phase]] != metrics[split + "_runs"]:
            raise ValueError("Unexpected fitting rows")
    return manifest, graphs, by_phase["training"], by_phase["validation"], by_phase["test"]


def predict(folder, m, graphs, tr, test):
    net, prep = load_model(folder, m, runtime_only=False)
    grid = feasible()
    out = {}
    for q in sorted({x.template for x in test}):
        _, objectives = predict_pool(net, prep, graphs[q], m["workloads"][q], grid)
        out[q] = {c: (y[0], y[2]) for c, y in zip(grid, objectives, strict=True)}
    pred = np.array([out[x.template][x.config] for x in test])
    ridge = operator_baseline(tr, test, graphs, prep)
    return pred, ridge


def summarize(items, preds):
    return {name: errors(p, items, LABELS)
            for name, p in zip(("graph_sage", "operator_ridge"), preds, strict=True)}


def archived(m, graphs, tr, va, te):
    # Evaluate both models on exactly the same configurations, including repeated trials.
    folder = HERE / "model"
    first = {r["run_id"]: r for r in rows("first-choices")}
    outputs = predict(folder, m, graphs, tr, te)
    metrics = read(folder / "metrics.json")
    validation = summarize(va, predict(folder, m, graphs, tr, va))
    for name, scores in validation.items():
        for k in LABELS:
            np.testing.assert_allclose(scores[k]["mae"], metrics[name][k]["mae"], rtol=1e-5)
    data, indices = [], []
    for i, (r, graph, ridge) in enumerate(zip(te, *outputs, strict=True)):
        if r.run_id in first:
            indices.append(i)
            np.testing.assert_allclose(graph, [float(first[r.run_id]["predicted_" + k]) for k in LABELS],
                                       rtol=1e-5)
        data.append(dict(run_id=r.run_id, template=r.template, first_choice=r.run_id in first,
                         graph_s=graph[0], graph_j=graph[1], ridge_s=ridge[0], ridge_j=ridge[1]))
    if len(indices) != 4 or len(te) != 204:
        raise ValueError("Incomplete held-out predictions")
    print("Validation", validation)
    print("All test", summarize(te, outputs))
    print("First choices", summarize([te[i] for i in indices], [a[indices] for a in outputs]))
    for q in sorted({r.template for r in te}):
        ix = [i for i, r in enumerate(te) if r.template == q]
        print(q, summarize([te[i] for i in ix], [a[ix] for a in outputs]))
    return data


def refits(m, graphs, tr, va, te):
    # Use the original validation set for early stopping. Rotate whole training templates.
    names = sorted({r.template for r in tr})
    folds = [set(names[i::5]) for i in range(5)]
    out = []
    for seed in SEEDS:
        for i, held in enumerate([set(), *folds]):
            train = [r for r in tr if r.template not in held]
            test = [r for r in tr if r.template in held] if held else te
            fit = {x.template for x in train + va}
            if fit.intersection(x.template for x in test):
                raise ValueError("Overlapping templates")
            sub = dict(m, workloads={q: m["workloads"][q] for q in fit})
            sub["split_id"] = key({q: w["split"] for q, w in sub["workloads"].items()})
            with TemporaryDirectory() as d:
                train_model(train, va, {q: graphs[q] for q in fit}, sub, Path(d),
                            runtime_only=False, seed=seed)
                predictions = predict(Path(d), m | {"split_id": sub["split_id"]}, graphs, train, test)
            for q in sorted({r.template for r in test}):
                ix = [k for k, r in enumerate(test) if r.template == q]
                scores = summarize([test[k] for k in ix], [p[ix] for p in predictions])
                out.append(dict(seed=seed, fold=i, template=q, n=len(ix), train_rows=len(train),
                                **{name+"_"+label: scores[name][label]["mae"]
                                   for name in scores for label in LABELS}))
            print("Completed", seed, "fold", i, flush=True)
    return out


def write(folder, name, records):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def verify_saved(records):
    saved = rows("test-predictions")
    for current, prior in zip(records, saved, strict=True):
        for field in ("template", "run_id", "first_choice"):
            if prior[field] != str(current[field]):
                raise ValueError("Prediction index mismatch for " + current["run_id"])
        for field in ("graph_s", "graph_j", "ridge_s", "ridge_j"):
            np.testing.assert_allclose(current[field], float(prior[field]), rtol=1e-5)
    print("Verified both predictions on all", len(records), "test rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--refit", action="store_true", help="Train three seeds on the original and five rotated splits")
    cli.add_argument("--out", type=Path, help="Write the derived CSV files to this directory")
    args = cli.parse_args()
    values = inputs()
    records = archived(*values)
    if args.out:
        write(args.out, "test-predictions.csv", records)
    else:
        verify_saved(records)
    if args.refit:
        records = refits(*values)
        if args.out:
            write(args.out, "refit-errors.csv", records)
