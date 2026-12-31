"""Summaries for the report. Read recorded evidence only, with no Spark or model training."""
import math
import statistics as stats
from collections import defaultdict

from .common import RESULTS, ROOT, CFG, read, utc
from .metrics import valid
from .provenance import check_model_inputs, check_design


def validation_breakdown(records, labels):
    """Compare predictions on exactly the observed validation configurations."""
    groups = defaultdict(list)
    for r in records:
        groups[r["template"]].append(r)
    for template, values in sorted(groups.items()):
        for i, label in enumerate(labels):
            for method in ("predicted", "operator_counts"):
                errors = [r[method][i] - r["actual"][i] for r in values]
                selected = min(values, key=lambda r: (r[method][i], r["config"]))
                best = min(r["actual"][i] for r in values)
                yield dict(template=template, objective=label,
                           model="GraphSAGE" if method == "predicted" else "Operator counts",
                           n=len(values), mae=stats.mean(map(abs, errors)),
                           rmse=math.sqrt(stats.mean(x*x for x in errors)), bias=stats.mean(errors),
                           selected_run=selected["run_id"], selected_observed=selected["actual"][i],
                           best_observed=best, gap_pct=100*(selected["actual"][i]/best - 1))


def model_summary(rows, m, kind):
    parent = RESULTS / "models" / kind
    if not (parent / "latest.json").exists():
        return None
    folder = parent / read(parent / "latest.json")["id"]
    info = read(folder / "metrics.json")
    check_model_inputs(rows, m, folder, kind == "runtime")
    validation = read(folder / "validation.json")
    if info["validation_runs"] != [r["run_id"] for r in validation]:
        raise ValueError("Validation predictions reference different runs")
    actual = {r["run_id"]:r for r in rows}
    for r in validation:
        obs = actual[r["run_id"]]
        if (r["template"] != obs["template"] or r["config"] != obs["config"]
                or r["actual"] != [obs[label] for label in info["labels"]]):
            raise ValueError("Validation labels differ from the ledger")
    for j, label in enumerate(info["labels"]):
        for field, model in (("predicted", "graph_sage"), ("operator_counts", "operator_ridge")):
            errors = [x[field][j] - x["actual"][j] for x in validation]
            for name, value in (("mae",stats.mean(map(abs,errors))),
                                ("rmse",math.sqrt(stats.mean(x*x for x in errors)))):
                if not math.isclose(info[model][label][name],value,rel_tol=1e-10,abs_tol=1e-12):
                    raise ValueError("Checkpoint metrics do not reproduce")
    preview = RESULTS / "previews" / folder.name / "index.json"
    forecasts = []
    if kind == "runtime" and preview.exists():
        from .preview import current
        for name in read(ROOT / "config/splits.json")["test"]:
            entry = current(name, m)
            if not entry:
                raise ValueError("Incomplete preview index")
            forecasts.append(dict(template=name, controls=entry["initial"], forecast_s=entry["predicted"][0],
                                  modeled_usd=entry["predicted"][1], candidates=len(entry["predictions"]),
                                  predicted_front=sum(p["front"] for p in entry["predictions"]),
                                  graph_id=entry["graph_id"], inference_s=entry["inference_s"]))
        if forecasts != read(preview)["predictions"]:
            raise ValueError("Forecast index mismatch")
    return dict(id=folder.name, metrics={k: info[k] for k in (
                    "labels", "train_rows", "validation_rows", "best_epoch", "graph_sage",
                    "operator_ridge", "checkpoint_sha256", "elapsed_s", "created", "runtime_only")},
                breakdown=list(validation_breakdown(validation, info["labels"])),
                validation=validation, forecasts=forecasts)


def timing_development(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["phase"] == "development" and not r["energy_required"] and r["status"] != "pending":
            groups[r["session"]].append(r)
    for sid, items in sorted(groups.items()):
        confirmed = [r for r in items if valid(r, False)]
        winner = min(confirmed,key=lambda r:r["runtime_s"],default=None)
        yield dict(session=sid, method=items[0]["method"], attempts=len(items), correct=len(confirmed),
                   template=items[0]["template"], first_s=items[0]["runtime_s"] if items[0] in confirmed else None,
                   best_s=winner["runtime_s"] if winner else None, best_attempt=winner["attempt"] if winner else None,
                   best_cost=winner["cost_usd"] if winner else None,
                   total_usd=sum(x["cost_usd"] for x in items),
                   optimizer_s=sum(x["decision"].get("overhead_s",0) for x in items),
                   violations=sum(bool(x.get("violations")) for x in items),
                   times=[r["runtime_s"] if valid(r,False) else None for r in items],
                   rules=[r["decision"]["reason"] for r in items])


def build_summary(rows, manifest, phases, workloads, comparisons, graph_meta):
    """Build one presentation input. This file never participates in recommendations."""
    datasets = []
    for family, src in manifest["sources"].items():
        tables = list(src["tables"].values())
        datasets.append(dict(family=family, scale=src["scale"], files=len(tables),
                             bytes=sum(t["bytes"] for t in tables), rows=sum(t["rows"] for t in tables)))
    models, designs = {}, {}
    for kind in ("runtime", "measured"):
        design = check_design(rows, manifest, kind == "runtime")
        if design:
            designs[kind] = design
        model = model_summary(rows, manifest, kind)
        if model:
            models[kind] = model
    thermal = ROOT / "evidence/m5/thermal_resume.json"
    fgcs = ROOT / "evidence/m4/comparison.json"
    cap = RESULTS / "capacity/summary.json"
    capacity = read(cap) if cap.exists() else None
    if capacity:
        cap_audit = read(RESULTS / "capacity/audit.json")
        if (cap_audit["pending"] or cap_audit["test_submissions"] or cap_audit["completed"] != 3
                or capacity["version"] == manifest["version"] or capacity["split"] != "train"):
            raise ValueError("Invalid capacity results")
    done = [r for r in rows if r["status"] != "pending"]
    tests = [r for r in done if r["phase"] == "test"]
    valid_tests = [r for r in tests if valid(r)]
    pilot = [{k: r.get(k) for k in ("template","run_id","config","runtime_s","cost_usd","energy_j",
              "input_bytes","tasks","rows","status","query_s")} for r in done if r["phase"] == "pilot"]
    timings = [r for r in done if valid(r,False)]
    timing = {}
    for key, vals in (("reference_plan_s", [g["elapsed_s"] for g in graph_meta]),
                      ("in_run_planning_s", [r["planned_s"] for r in timings]),
                      ("query_action_s", [r["query_s"] for r in timings]),
                      ("submit_s", [r["runtime_s"] for r in timings]),
                      ("other_s", [r["runtime_s"]-r["planned_s"]-r["query_s"] for r in timings])):
        if vals:
            timing[key] = dict(n=len(vals), mean=stats.mean(vals), median=stats.median(vals),
                               total=sum(vals), minimum=min(vals), maximum=max(vals))
    return dict(created=utc(), version=manifest["version"], split_id=manifest["split_id"],
                timing=timing,
                design=designs, config=CFG, counts=dict(closed=len(done), pending=len(rows)-len(done),
                safe_timings=sum(bool(valid(r,False)) for r in done),
                measured=sum(r.get("energy_j") is not None for r in done),
                violations=sum(bool(r.get("violations")) for r in done),
                incorrect=sum(r["status"]=="incorrect" for r in done),
                failures=sum(r["status"] in ("failed","timeout","aborted","missing_energy") for r in done),
                tests=len(tests),
                measured_tests=len(valid_tests), test_templates=len({r["template"] for r in tests})),
                datasets=datasets, pilot=pilot, phase={p["phase"]:p for p in phases}, workloads=workloads,
                models=models, development=list(timing_development(rows)), comparisons=comparisons,
                graphs=[{k:v[k] for k in ("template","family","split","operators","edges","input_bytes")}
                        for v in graph_meta], historical=read(fgcs) if fgcs.exists() else None,
                thermal=read(thermal) if thermal.exists() else None, capacity=capacity)
