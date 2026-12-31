"""All losses are minimized. Measured sets never contain model predictions."""
import math
from collections import defaultdict
from .common import CFG


def dominates(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Mismatched objective dimensions")
    return all(x <= y for x,y in zip(a,b)) and any(x < y for x,y in zip(a,b))


def nondominated(points):
    if not points:
        return []
    if not all(len(x)==len(points[0]) and all(math.isfinite(t) for t in x) for x in points):
        raise ValueError("Malformed objective vector")
    return [i for i,p in enumerate(points) if not any(dominates(q,p) for q in points)]


def vector(row):
    return tuple(row.get(k) for k in ("runtime_s","cost_usd","energy_j"))


def valid(row, energy=True):
    outcomes = vector(row)[:3 if energy else 2]
    return (row["status"] == "ok" and row.get("output_ok") and not row.get("violations")
            and all(v is not None and math.isfinite(v) and v > 0 for v in outcomes)
            and (not energy or row.get("domain")=="package-0"))


def normalized(point):
    scales = CFG["evaluation"]["normalization"]
    return tuple(x/scale for x,scale in zip(point, scales, strict=True))


def score(row):
    return sum(normalized(vector(row)))/3


def hypervolume(points, reference):
    """Exact union of dominated axis-aligned boxes by recursive slicing (losses)."""
    ref = tuple(reference)
    if not ref or not all(math.isfinite(t) for t in ref):
        raise ValueError("Invalid reference")
    good = []
    for p in points:
        if len(p) != len(ref) or not all(math.isfinite(t) for t in p):
            raise ValueError("Invalid dimensions or missing values")
        if all(x < r for x,r in zip(p,ref)):
            good.append(tuple(p))
    if not good:
        return 0.0
    if len(ref) == 1:
        return ref[0] - min(p[0] for p in good)
    ordered = sorted(set(p[0] for p in good)) + [ref[0]]
    return sum((right-left) * hypervolume([p[1:] for p in good if p[0] <= left], ref[1:])
               for left, right in zip(ordered, ordered[1:]))


def pareto(rows):
    ok = [r for r in rows if valid(r)]
    pts = [vector(r) for r in ok]
    return [ok[i] for i in nondominated(pts)]


def roles(rows):
    front = pareto(rows)
    if not front:
        return {}
    choices = {label: min(front, key=lambda r: (r[k],r["attempt"]))["run_id"]
               for k,label in (("runtime_s","fastest"),("energy_j","lowest_energy"),("cost_usd","cheapest"))}
    choices["balanced"] = min(front,key=lambda r:(score(r),r["attempt"]))["run_id"]
    return choices


def summarize_session(rows, reference_best=None):
    rows = sorted(rows,key=lambda r:r["attempt"])
    if len({r["session"] for r in rows}) != 1 or [r["attempt"] for r in rows] != list(range(1,len(rows)+1)):
        raise ValueError("One contiguous session required")
    cost_sum = energy_sum = n_energy = unsafe = failures = wrong = 0
    best = None
    points, curves = [], []
    for row in rows:
        if row["status"] == "pending":
            break
        unsafe += int(bool(row.get("violations")))
        wrong += int(row["status"] == "incorrect")
        failures += int(row["status"] in {"failed","timeout","aborted","missing_energy"})
        cost_sum += row["cost_usd"]
        if row.get("energy_j") is not None:
            n_energy += 1
            energy_sum += row["energy_j"]
        if valid(row):
            points.append(normalized(vector(row)))
            best = min(best,score(row)) if best is not None else score(row)
        curves.append(dict(session=row["session"],phase=row["phase"],method=row["method"],
                           template=row["template"], seed=row["seed"], attempt=row["attempt"],run_id=row["run_id"],
                           status=row["status"], runtime_s=row.get("runtime_s"), cost_usd=row["cost_usd"],
                           energy_j=row.get("energy_j"), eligible=bool(valid(row)),
                           best_score=best, regret=None if best is None or reference_best is None else best-reference_best,
                           hypervolume=hypervolume(points,CFG["evaluation"]["reference"]) if points else None,
                           violation_pct=100*unsafe/row["attempt"], violations=unsafe,
                           incorrect=wrong, failures=failures, feasible=len(points),
                           cumulative_cost_usd=cost_sum, measured_jobs=n_energy,
                           cumulative_energy_j=energy_sum if n_energy == row["attempt"] else None))
    return curves


def summarize_evaluation(rows, stopped):
    """Publish pooled empirical regret only when all methods have closed for the workload."""
    groups = defaultdict(list)
    for r in rows:
        if r["phase"]=="test":
            if r["method"] not in CFG["evaluation"]["methods"]:
                raise ValueError("Unregistered method in comparison")
            groups[r["template"], r["seed"], r["version"]].append(r)
    curves, selected, fronts = [], [], []
    for (name, seed, version), block in groups.items():
        by_method = defaultdict(list)
        for r in block:
            by_method[r["method"]].append(r)
        closed = set()
        for method, trials in by_method.items():
            cap = 1 if method == "default" else min(10, CFG["limits"]["attempts"])
            if len(trials) > cap:
                raise ValueError("Too many attempts for " + method)
            if not any(r["status"]=="pending" for r in trials) and (
                    len(trials) == cap or trials[0]["session"] in stopped):
                closed.add(method)
        complete = closed == set(CFG["evaluation"]["methods"])
        best = min((score(r) for r in block if valid(r)),default=None) if complete else None
        default = next((r for r in by_method.get("default",[]) if r["attempt"]==1 and valid(r)), None)
        for method, trials in by_method.items():
            session_steps = summarize_session(trials,best)
            curves.extend(session_steps)
            if not session_steps:
                continue
            front, chosen = pareto(trials), roles(trials)
            for r in front:
                fronts.append({**{k:r[k] for k in ["session","template","method","seed","run_id","attempt","runtime_s","cost_usd","energy_j"]},
                               "labels":", ".join(k for k,rid in chosen.items() if rid==r["run_id"])})
            first = min(trials,key=lambda r:r["attempt"])
            # The final selection is an existing submission. Charging it a second time would
            # confuse the total search cost with the cost of running the selected job once.
            balanced = next((r for r in trials if r["run_id"]==chosen.get("balanced")), None)
            comparison = dict.fromkeys(("fastest", "cheapest", "lowest_energy", "balanced"))
            comparison.update(version=version, session_closed=method in closed,
                              default_run=default["run_id"] if default else None,
                              first_eligible=bool(valid(first)),
                              balanced_attempt=balanced["attempt"] if balanced else None)
            for metric in ("runtime_s","cost_usd","energy_j"):
                comparison["balanced_"+metric] = balanced[metric] if balanced else None
                for label, observation in (("first",first),("balanced",balanced)):
                    comparison[label+"_"+metric+"_vs_default_pct"] = (
                        100*(observation[metric]/default[metric]-1)
                        if default and observation and valid(observation) else None)
            selected.append({**session_steps[-1], **comparison,
                             "first_run":first["run_id"],"first_status":first["status"],
                             "first_runtime_s":first.get("runtime_s"), "first_energy_j":first.get("energy_j"),
                             "first_cost_usd":first["cost_usd"], "reference_closed":complete,
                             "pooled_best":best, "front_size":len(front), **chosen})
    return curves, selected, fronts
