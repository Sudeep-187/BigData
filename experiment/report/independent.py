"""Pure Python cross-checks for observations and T/C/E rankings, with no project imports.

Use inclusion-exclusion for the ten-point hypervolume check. The online code uses a
different algorithm (recursive slices). No observations are created or updated here.
"""
from collections import defaultdict
from datetime import datetime
import itertools
import json
import math
import statistics


FIELDS = ("runtime_s", "cost_usd", "energy_j")


def require(valid, why):
    if not valid:
        raise ValueError(why)


def same(x, y):
    if x is None or y is None:
        return x is y
    return math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-12)


def check_trace(row, meter):
    uid = row["run_id"]
    limits = row["limits"]
    span = meter["range_uj"]
    samples = meter["samples"]
    require(meter["domain"] == row["domain"] == "package-0"
            and meter["device"] == "/sys/class/powercap/intel-rapl:0/energy_uj"
            and meter["access"] in {"powercap","authorized local read-only descriptor"}
            and meter["unit"] == "microjoules" and not meter["error"]
            and meter["sample_interval_s"] == limits["sample_interval_s"]
            and 0 < limits["max_package_w"]*limits["gap_s"]*1e6 < span
            and len(samples) >= 2, "Invalid meter or sampling metadata for "+uid)
    clocks = [row["start_utc"], *[s["time_utc"] for s in samples], row["end_utc"]]
    stamp = [datetime.fromisoformat(t) for t in clocks]
    require(all(t.utcoffset() is not None for t in stamp) and stamp == sorted(stamp),
            "Counter timestamps outside application for "+uid)
    elapsed = (samples[-1]["mono_ns"]-samples[0]["mono_ns"])/1e9
    require(abs(elapsed-row["runtime_s"]) < 0.15 and
            all(type(s["uj"]) is int and 0 <= s["uj"] <= span for s in samples),
            "Invalid measurement window or counter range for "+uid)
    wraps = 0
    for first, last in itertools.pairwise(samples):
        gap = (last["mono_ns"]-first["mono_ns"])/1e9
        change = last["uj"]-first["uj"]
        if change < 0:
            change += span
            wraps += 1
        require(0 < gap <= limits["gap_s"] and (gap <= .1 or change > 0)
                and 0 <= change <= (gap+.002)*limits["max_package_w"]*1e6,
                "Lost, frozen or implausible counter sample for "+uid)
    # The telescoping expression below is independent of the runner's sum of deltas.
    joules = (samples[-1]["uj"]-samples[0]["uj"]+span*wraps)/1e6
    require(wraps == meter["wraps"] and joules == meter["energy_j"] == row["energy_j"] > 0,
            "Incorrect package joules for "+uid)
    return len(samples)


def feasible(row, cfg, measured=True):
    values = FIELDS if measured else FIELDS[:2]
    return (row["status"] == "ok" and row.get("output_ok") and not row.get("violations")
            and all(row.get(k) is not None and 0 < row[k] < math.inf for k in values)
            and (not measured or row.get("domain") == "package-0")
            and row["runtime_s"] <= cfg["limits"]["deadline_s"])


def undominated(points):
    keep = set()
    for uid, point in points.items():
        if not any(other != point and all(a<=b for a,b in zip(other,point,strict=True))
                   for other in points.values()):
            keep.add(uid)
    return keep


def volume(points, ref):
    """Measure the union by adding boxes, subtracting pairs, adding triples and so on."""
    points = [tuple(p) for p in points if all(v < r for v,r in zip(p,ref,strict=True))]
    require(len(points) <= 10, "Unexpected number of attempts")
    terms = []
    for size in range(1,len(points)+1):
        for group in itertools.combinations(points,size):
            corner = [max(axis) for axis in zip(*group,strict=True)]
            terms.append((-1)**(size+1) * math.prod(r-v for v,r in zip(corner,ref,strict=True)))
    return math.fsum(terms)


def check_prediction(base, row, model, cfg):
    name = row["template"]
    file = (base/row["decision"]["pre_run_forecast"]).resolve()
    require(file.parent == (base/"results/predictions").resolve(), "Unexpected prediction path")
    pred = json.loads(file.read_text())
    require(pred["template"] == name and pred["version"] == row["version"]
            and pred["split_id"] == row["split_id"] and pred["graph_id"] == row["graph_id"]
            and pred["decision_time"] <= row["decision_utc"] <= row["start_utc"]
            and pred["checkpoint_sha256"] == model["metrics"]["checkpoint_sha256"] == row["checkpoint"]
            and not pred["runtime_only"] and pred["objectives"] == list(FIELDS)
            and len(pred["embedding"]) == 64 and all(map(math.isfinite,pred["embedding"])),
            "Mismatched prediction inputs for "+name)
    items = pred["predictions"]
    configs = [tuple(p["config"]) for p in items]
    values = {tuple(i["config"]):tuple(i["predicted"]) for i in items}
    live_size = row["decision"]["pool_size"]
    require(len(values) == len(items) and 0 < live_size <= len(items)
            and (live_size == len(items) or row["phase"] == "test"),
            "Duplicate or missing candidates")
    cluster, price = cfg["cluster"],cfg["tariff"]
    for controls, losses in values.items():
        n,c,m,p,a = controls
        require(all(type(value) is type(cfg["knobs"][key][0]) and value in cfg["knobs"][key]
                    for key,value in zip("ncmpa",controls,strict=True))
                and n*c <= cluster["cores"] and n*m <= cluster["heap_gib"],"Out-of-bounds forecast")
        hourly=(n*c+cluster["driver_cores"])*price["cpu_hour"]+(n*m+cluster["driver_gib"])*price["gib_hour"]
        require(len(losses) == 3 and all(0<v<math.inf for v in losses)
                and same(losses[1],losses[0]*hourly/3600),"Invalid predicted price or objective")
    front = undominated(values)
    bounds = [(min(x),max(x)) for x in zip(*values.values(),strict=True)]
    distance = {k:math.hypot(*[(v-lo)/(hi-lo or 1) for v,(lo,hi) in zip(vs,bounds,strict=True)])
                for k,vs in values.items()}
    for c,i in zip(configs,items,strict=True):
        require((c in front) == i["front"] and same(distance[c],i["distance"]), "Forecast ranking mismatch")
    selected = min(front,key=lambda c:(distance[c],c))
    require(list(selected) == pred["initial"] == row["config"]
            and list(values[selected]) == pred["predicted"] == row["decision"]["predicted"],
            "First choice differs from frozen forecast for "+name)
    return len(items)


def check_online(base, rows, summary, curves, fronts, stops):
    cfg = summary["config"]
    metrics = cfg["evaluation"]
    scale, ref = metrics["normalization"],metrics["reference"]
    sessions, blocks = defaultdict(list),defaultdict(dict)
    by_uid = {r["run_id"]:r for r in rows}
    predictions = proposals = bo = 0
    for row in rows:
        if row["phase"] in {"development","test"}:
            sessions[row["session"]].append(row)
    for sid, batch in sessions.items():
        first = batch[0]
        method = first["method"]
        cap = 1 if method == "default" else min(10,cfg["limits"]["attempts"])
        require(method in metrics["methods"] and 0 < len(batch) <= cap
                and [r["attempt"] for r in batch] == list(range(1,len(batch)+1))
                and len(set(tuple(r["config"]) for r in batch)) == len(batch),
                "Trial cap, duplicate allocation or attempt order problem in "+sid)
        require(sid == "/".join(str(first[k]) for k in ("phase","template","method","seed")),
                "Wrong session identity")
        if first["phase"] == "test":
            key = first["template"],first["seed"]
            require(first["seed"] in cfg["seeds"] and method not in blocks[key]
                    and all(r["energy_required"] and r["split"] == "test" for r in batch),
                    "Invalid test session "+sid)
            blocks[key][method] = (sid,len(batch)==cap or sid in stops)
        if method == "full":
            predictions += check_prediction(base,first,summary["models"]["measured"],cfg)
        spent = 0.
        prior = []
        for r in batch:
            decision = r["decision"]
            require(all(r[k] == first[k] for k in ("template","seed","method","phase","version","protocol"))
                    and r["limits"] == cfg["limits"] and same(r["remaining_before_usd"],r["limits"]["session_usd"]-spent)
                    and r["reserved_usd"]+spent <= cfg["limits"]["session_usd"]+1e-12,
                    "Cross-session observation or overspend in "+sid)
            spent += r["cost_usd"]
            require(spent <= cfg["limits"]["session_usd"]+1e-12 or "spend" in r["violations"],
                    "Unreported overspend in "+sid)
            if decision["reason"] in {"qLogNEI","qLogNEHVI"}:
                single = method == "runtime_bo"
                expected = [p["run_id"] for p in prior if feasible(p,cfg,not single)]
                require(method in {"runtime_bo","no_gnn","full"} and r["attempt"]>=4
                        and decision["reason"] == ("qLogNEI" if single else "qLogNEHVI")
                        and expected == decision["observations"] and len(expected) >= cfg["online"]["min_observations"]
                        and decision["seed"] == r["seed"]+r["attempt"],"Invalid Bayesian history")
                bo += 1
            if method == "fgcs":
                require(not r["config"][-1],"Unexpected AQE in adapted FGCS")
                if not prior:
                    require(r["config"] == cfg["reference"],"Wrong FGCS initial characterization")
                else:
                    folder = (base/decision["evidence"]).resolve()
                    require(folder.parent == (base/"results/fgcs/decisions").resolve(),"Invalid FGCS path")
                    data = json.loads((folder/"inputs.json").read_text())
                    answer = json.loads((folder/"suggestion.json").read_text())
                    valid = [p["run_id"] for p in prior if feasible(p,cfg,r["energy_required"])]
                    require([d["_id"] for d in data["observed"]] == decision["replayed"] == valid
                            and data["seed"] == r["seed"] and answer["controls"] == r["config"]
                            and r["config"] in data["candidates"][-1] == decision["fgcs_candidates"]
                            and len(data["source"]) == decision["source_count"], "FGCS replay differs")
                    expected_phase = "training" if r["energy_required"] else "runtime-training"
                    require({d["_id"] for d in data["source"]} == {
                        x["run_id"] for x in rows if x["phase"] == expected_phase and x["split"] == "train"
                        and x["template"] != r["template"] and not x["config"][-1]
                        and x["version"] == r["version"] and x["end_utc"] <= r["decision_utc"]
                        and feasible(x,cfg,r["energy_required"])}, "Unapproved FGCS history")
                    for d in data["source"]+data["observed"]:
                        orig = by_uid[d["_id"]]
                        require(d["time_execution"] == orig["runtime_s"] and d["app_benchmark_workload"] == orig["template"],
                                "Incorrect replay label")
                    proposals += 1
            prior.append(r)
    curve_by_run = {r["run_id"]:r for r in curves}
    front_by_session = defaultdict(set)
    for f in fronts:
        front_by_session[f["session"]].add(f["run_id"])
    compared = {s["session"]:s for s in summary["comparisons"]}
    tests = [r for r in rows if r["phase"] == "test"]
    require(len(curve_by_run) == len(curves) == len(tests) and len(compared) == len(summary["comparisons"])
            == len({r["session"] for r in tests}),"Wrong number of comparison curves or summaries")
    def point(r):
        return tuple(r[k]/s for k,s in zip(FIELDS,scale,strict=True))
    for key, block in blocks.items():
        complete = set(block)==set(metrics["methods"]) and all(flag for sid,flag in block.values())
        pooled = min((statistics.mean(point(r)) for sid,_ in block.values() for r in sessions[sid]
                      if feasible(r,cfg)),default=None) if complete else None
        for method,(sid,closed) in block.items():
            batch = sessions[sid]
            item = compared[sid]
            require(item["session_closed"]==closed and item["reference_closed"]==complete
                    and same(item["pooled_best"],pooled) and item["first_run"]==batch[0]["run_id"]
                    and item["first_eligible"]==feasible(batch[0],cfg),"First attempt or empirical reference mismatch")
            pool = {}
            for i,r in enumerate(batch,1):
                if feasible(r,cfg):
                    pool[r["run_id"]] = point(r)
                best = min(map(statistics.mean,pool.values()),default=None)
                prefix = batch[:i]
                expected = dict(best_score=best,regret=None if best is None or pooled is None else best-pooled,
                                hypervolume=volume(pool.values(),ref) if pool else None,
                                cumulative_cost_usd=sum(p["cost_usd"] for p in prefix),
                                cumulative_energy_j=sum(p["energy_j"] for p in prefix)
                                    if all(p.get("energy_j") is not None for p in prefix) else None,
                                violation_pct=100*sum(bool(p.get("violations")) for p in prefix)/i)
                curve=curve_by_run[r["run_id"]]
                require(curve["session"]==sid and int(curve["attempt"])==i,"Unexpected trial number")
                for k,v in expected.items():
                    actual = float(curve[k]) if curve[k] else None
                    require(same(v,actual) and (i<len(batch) or same(item[k],actual)), "Recomputed "+k+" differs in "+sid)
            frontier = undominated(pool)
            require(frontier == front_by_session[sid] and len(frontier) == item["front_size"],"Measured front mismatch")
            for j,name in enumerate(("fastest","cheapest","lowest_energy","balanced")):
                expected_id = min(frontier,key=lambda uid:(
                    pool[uid][j] if j<3 else statistics.mean(pool[uid]),by_uid[uid]["attempt"]),default=None)
                require(item[name]==expected_id,"Incorrect "+name+" selection for "+sid)
            for k in FIELDS:
                chosen = by_uid[item["balanced"]][k] if item["balanced"] else None
                require(same(item["first_"+k],batch[0].get(k)) and same(item["balanced_"+k],chosen),
                        "First or selected job result mismatch")
    require(len(fronts)==sum(len(s) for s in front_by_session.values()),"Duplicate frontier point")
    return dict(online_sessions=len(sessions),test_sessions=len(compared),bo_selections=bo,
                adapted_fgcs_proposals=proposals,measured_forecast_candidates=predictions,
                recomputed_curve_rows=len(curves),measured_front_points=len(fronts))
