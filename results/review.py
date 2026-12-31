"""Post-test calculations from the published archive. No model fitting or Spark required."""
import csv
import cmath
from collections import Counter
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METRICS = ("runtime_s", "cost_usd", "energy_j")
FIXED = (1, 1, 1, 64, True)


def rows(name):
    with (HERE / "data" / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def config(r):
    return (*(int(r[k]) for k in "ncmp"), r["a"] == "True")


def vector(row):
    return tuple(float(row[k]) for k in METRICS)


def average(vectors):
    return tuple(map(mean, zip(*vectors, strict=True)))


def change(point, base):
    return tuple(100 * (x / y - 1) for x, y in zip(point, base, strict=True))


def break_even(spent, saving):
    return math.ceil(spent / saving) if saving > 0 else None


def concentration(times, period=.5):
    return abs(sum(cmath.exp(2j * math.pi * x / period) for x in times) / len(times))


def report():
    trials = rows("trials")
    timings = rows("action-times")
    times = {t["run_id"]: t for t in timings}
    valid = {r["run_id"]: r for r in trials if r["status"] == "ok"}
    if len(times) != len(timings) or times.keys() != valid.keys():
        raise ValueError("Missing, extra or duplicate action timings")
    for rid, t in times.items():
        p, a = float(t["planned_s"]), float(t["query_s"])
        if not (p > 0 and a > 0 and p + a <= float(valid[rid]["runtime_s"])
                and 0 < float(t["to_app_end_s"]) < float(valid[rid]["runtime_s"])):
            raise ValueError("Invalid timing components " + rid)
    test = [r for r in trials if r["phase"] == "test" and r["eligible_3d"] == "True"]
    if len(test) != 204:
        raise ValueError("Incomplete evaluation")
    for field in ("runtime_s", "query_s", "to_app_end_s"):
        durations = [float(r[field] if field in r else times[r["run_id"]][field]) for r in test]
        print(field, "half-second concentration", round(concentration(durations), 4))
    defaults = {r["template"]: vector(r) for r in test if r["method"] == "default"}
    selections = rows("comparisons")
    fixed, payback, methods = [], {}, {}
    for name, base in defaults.items():
        same = [r for r in test if r["template"] == name and config(r) == FIXED]
        fixed.append(change(average(map(vector, same)), base))
        print(name, "fixed observations", len(same), "change %", fmt(fixed[-1]))
    print("One-core mean change %", fmt(average(fixed)))
    shares = []
    for r in test:
        terms = [v / s for v, s in zip(vector(r), (90, .006, 9000))]
        shares.append([100 * t / sum(terms) for t in terms])
    print("Mean shares of original score %", fmt(average(shares)))

    def relative(r):
        return mean(v / b for v, b in zip(vector(r), defaults[r["template"]]))

    for method in dict.fromkeys(s["method"] for s in selections):
        original, post, gaps, changes, actions = [], [], [], [], []
        for s in selections:
            if s["method"] != method:
                continue
            name = s["template"]
            base = defaults[name]
            candidates = [r for r in test if r["session"] == s["session"]]
            selected = valid[s["balanced"]]
            new = min(candidates, key=lambda r: (relative(r), int(r["attempt"])))
            original.append(change(vector(selected), base))
            actions.append(float(times[selected["run_id"]]["query_s"]))
            post.append(change(vector(new), base))
            gaps.append(relative(new) - min(relative(r) for r in test if r["template"] == name))
            if new != selected:
                changes.append((name, selected["attempt"], new["attempt"]))
            if method == "full":
                payback[name] = tuple(break_even(sum(float(r[k]) for r in candidates),
                                                base[i] - float(selected[k]))
                                      for i, k in enumerate(METRICS) if i)
        methods[method] = average(original), average(post), mean(gaps)
        print(method, "original %", fmt(average(original)), "mean collect s", round(mean(actions), 4),
              "post hoc %", fmt(average(post)), "relative gap", round(mean(gaps), 6), changes)
    print("Break-even reruns (USD, J)", payback)
    return methods, payback


def fmt(values):
    return ", ".join(f"{x:.4f}" for x in values)


def model_checks():
    data = rows("trials")
    test = {r["run_id"]: r for r in data if r["phase"] == "test"}
    predictions = rows("test-predictions")
    first = {r["run_id"] for r in rows("first-choices")}
    if Counter(p["run_id"] for p in predictions) != Counter(test.keys()):
        raise ValueError("Missing or repeated prediction")
    errors = {}
    for p in predictions:
        rid = p["run_id"]
        if p["template"] != test[rid]["template"] or p["first_choice"] != str(rid in first):
            raise ValueError("Prediction label mismatch for " + rid)
        errors[rid] = [abs(float(p[k]) - float(test[rid][target]))
                       for k, target in (("graph_s", "runtime_s"), ("graph_j", "energy_j"),
                                         ("ridge_s", "runtime_s"), ("ridge_j", "energy_j"))]
    print("MAE in seconds and joules, GraphSAGE followed by Ridge")
    print("All test rows", fmt(average(errors.values())))
    print("First choices", fmt(average(errors[rid] for rid in first)))
    train = Counter(r["template"] for r in data if r["phase"] == "training" and r["status"] == "ok")
    folds = {q: 1 + i % 5 for i, q in enumerate(sorted(train))}
    counts = Counter(r["template"] for r in test.values())
    fits = rows("refit-errors")
    fields = ("graph_sage_runtime_s", "graph_sage_energy_j", "operator_ridge_runtime_s", "operator_ridge_energy_j")
    if {r["seed"] for r in fits} != {"24017", "24043", "24101"}:
        raise ValueError("Missing training seed")
    for seed in sorted({r["seed"] for r in fits}):
        for original in (True, False):
            expected = counts if original else train
            block = [r for r in fits if r["seed"] == seed and (r["fold"] == "0") == original]
            if Counter(r["template"] for r in block) != Counter(expected.keys()):
                raise ValueError("Unexpected refit templates")
            for row in block:
                q = row["template"]
                excluded = sum(n for name, n in train.items() if folds[name] == int(row["fold"]))
                if (int(row["n"]) != expected[q] or int(row["fold"]) != folds.get(q, 0)
                        or int(row["train_rows"]) != sum(train.values()) - excluded
                        or not all(0 <= float(row[k]) < math.inf for k in fields)):
                    raise ValueError("Incorrect split or error for " + q)
                if original and seed == "24017":
                    values = average(e for rid, e in errors.items() if test[rid]["template"] == q)
                    if any(not math.isclose(float(row[k]), v, rel_tol=1e-5) for k, v in zip(fields, values)):
                        raise ValueError("Refit differs from archived model on " + q)
            print(seed, "original" if original else "rotated",
                  fmt(average([float(r[k]) for k in fields] for r in block)))


if __name__ == "__main__":
    report()
    model_checks()
