"""Read-only inference for the viva. These files are never inputs to online tuning."""
import math

from .common import CFG, ROOT, RESULTS, key, read, save, digest
from .metrics import nondominated
from .plan import read_plan
from .resources import available_gib, feasible, cost


def validate_preview(data, name, manifest, checkpoint):
    """Check provenance and recompute the two-dimensional decision from saved scores."""
    graph = read_plan(manifest, name)[0]
    spec = manifest["workloads"][name]
    if (spec["split"] != "test" or data["template"] != name or not data["runtime_only"]
            or data["objectives"] != ["runtime_s", "cost_usd"]
            or data["version"] != manifest["version"] or data["split_id"] != manifest["split_id"]
            or data["graph_id"] != graph["graph_id"] or data["checkpoint_sha256"] != checkpoint
            or len(data["embedding"]) != 64 or not all(map(math.isfinite, data["embedding"]))):
        raise ValueError("Mismatched diagnostic preview")
    items = data["predictions"]
    pool = feasible(data["available_gib"])
    if not pool or [list(c) for c in pool] != [item["config"] for item in items]:
        raise ValueError("Preview candidates differ from the frozen resource snapshot")
    values = [item["predicted"] for item in items]
    for c, point in zip(pool, values, strict=True):
        if (len(point) != 2 or not all(math.isfinite(x) and x > 0 for x in point)
                or not math.isclose(point[1], cost(c, point[0]), rel_tol=1e-10)):
            raise ValueError("Invalid predicted time or modeled cost")
    front = nondominated(values)
    if front != [i for i, item in enumerate(items) if item["front"]]:
        raise ValueError("Inconsistent predicted front")
    limits = [(min(col), max(col)) for col in zip(*values)]
    def distance(i):
        return math.sqrt(sum(((v-lo)/(hi-lo if hi > lo else 1))**2
                             for v, (lo, hi) in zip(values[i], limits)))
    if any(not math.isclose(distance(i), p["distance"], abs_tol=1e-10) for i, p in enumerate(items)):
        raise ValueError("Inconsistent normalized distance")
    best = min(front, key=lambda i: (items[i]["distance"], pool[i]))
    if data["initial"] != list(pool[best]) or data["predicted"] != values[best]:
        raise ValueError("Inconsistent first choice")
    return data


def current(name, manifest):
    """Load a saved preview only when it matches the current diagnostic checkpoint."""
    parent = RESULTS / "models/runtime"
    if not (parent / "latest.json").is_file() or manifest["workloads"][name]["split"] != "test":
        return None
    folder = parent / read(parent / "latest.json")["id"]
    path = RESULTS / "previews" / folder.name / (name + ".json")
    if not path.exists():
        return None
    checkpoint = digest(folder / "model.pt")
    if checkpoint != read(folder / "metrics.json")["checkpoint_sha256"]:
        raise ValueError("The diagnostic checkpoint has changed")
    return validate_preview(read(path), name, manifest, checkpoint)


def preview():
    """Save an illustrative forecast without opening the ledger or executing Spark."""
    from benchmarks.generate import manifest
    from .model import recommend
    from .online import latest_model

    m = manifest()
    folder = latest_model(runtime_only=True)
    info = read(folder / "metrics.json")
    splits = read(ROOT / "config/splits.json")
    if (set(info["train_templates"]) != set(splits["train"])
            or set(info["validation_templates"]) != set(splits["validation"])
            or not info["runtime_only"] or info["labels"] != ["runtime_s"]):
        raise ValueError("Wrong training coverage for a timing preview")
    parent = RESULTS / "previews" / folder.name
    memory = available_gib()
    pool = feasible(memory)
    summary = []
    for name in splits["test"]:
        if m["workloads"][name]["split"] != "test":
            raise ValueError("Preview template outside frozen holdout")
        row = current(name, m)
        if row is None:
            row = recommend(folder, m, name, pool, runtime_only=True)
            row.update(available_gib=memory, study=CFG["study"],
                       purpose="Runtime-only forecast. No Spark submission, energy target or measured outcome.")
            validate_preview(row, name, m, info["checkpoint_sha256"])
            save(parent / (name + ".json"), row, exclusive=True)
        summary.append(dict(template=name, controls=row["initial"], forecast_s=row["predicted"][0],
                            modeled_usd=row["predicted"][1], candidates=len(row["predictions"]),
                            predicted_front=sum(p["front"] for p in row["predictions"]),
                            graph_id=row["graph_id"], inference_s=row["inference_s"]))
        print("Forecast only", summary[-1], flush=True)
    index = dict(id=folder.name, checkpoint_sha256=info["checkpoint_sha256"], version=m["version"],
                 predictions=summary, forecast_digest=key(summary))
    path = parent / "index.json"
    if path.exists():
        if read(path) != index:
            raise ValueError("Diagnostic preview summary differs")
    else:
        save(path, index, exclusive=True)
    print("No experiments submitted.", path)
    return index
