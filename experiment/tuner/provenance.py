"""Cross-check plans, saved sampling decisions, model inputs and baseline histories."""
from collections import Counter
import random

from .common import CFG, ROOT, RESULTS, digest, key, read
from .ledger import Halt
from .metrics import valid
from .resources import Config


def sampling_order(name, grid, n, seed):
    order = grid[:n]
    random.Random(seed ^ int(key(name)[:8], 16)).shuffle(order)
    return order


def check_design(rows, manifest, runtime_only, *, require_complete=False):
    """Each template must be an exact prefix of its frozen permutation, including failures."""
    prefix = "runtime-" if runtime_only else ""
    groups = {prefix + "training": ("train", CFG["training"]["per_template"]),
              prefix + "validation": ("validation", CFG["training"]["validation_per_template"])}
    block = [r for r in rows if r["phase"] in groups]
    if not block and not require_complete:
        return None
    from .offline import design
    seed = CFG["seed"]
    design_file = RESULTS / "design" / (prefix + "offline.json")
    protocol = read(design_file)
    grid = [list(c) for c in design(seed, CFG["training"]["per_template"])]
    if protocol != dict(version=manifest["version"], split_id=manifest["split_id"],
                        config_hash=key(CFG), seed=seed, grid=grid, runtime_only=runtime_only):
        raise Halt("Changed offline design or input version")
    expected = {name: (phase, split, sampling_order(name, grid, n, seed))
                for phase, (split, n) in groups.items() for name, spec in manifest["workloads"].items()
                if spec["split"] == split}
    # Reconstruct the global order as well as each template's own permutation.
    # A truncated round can resume only after its exact last reserved slot.
    splits = read(ROOT / "config/splits.json")
    schedule = []
    for i in range(CFG["training"]["per_template"]):
        names = [name for split, n in groups.values() if i < n for name in splits[split]]
        random.Random(seed+i).shuffle(names)
        for name in names:
            phase, _, permutation = expected[name]
            schedule.append(dict(phase=phase, template=name, round=i+1, config=permutation[i]))
    seen = Counter()
    for index, r in enumerate(block):
        name = r["template"]
        if name not in expected:
            raise Halt("Undeclared template in offline data")
        if index >= len(schedule) or name != schedule[index]["template"]:
            raise Halt("Offline schedule order changed at " + r["run_id"])
        phase, split, permutation = expected[name]
        i = seen[name]
        if (i >= len(permutation) or r["phase"] != phase or r["split"] != split or
                r["version"] != manifest["version"] or r["split_id"] != manifest["split_id"] or
                r["method"] != "maximin" or r["seed"] != seed or r["protocol"] != key(protocol) or
                r["attempt"] != i + 1 or r["decision"]["round"] != i + 1 or
                r["config"] != permutation[i] or r["energy_required"] != (not runtime_only)):
            raise Halt("Offline assignment mismatch for " + r["run_id"])
        seen[name] += 1
    goal = sum(len(settings) for _, _, settings in expected.values())
    closed = sum(r["status"] != "pending" for r in block)
    if require_complete and closed != goal:
        raise Halt(f"Only {closed} of {goal} offline attempts closed. Resume the existing collection first.")
    return dict(design_sha256=key(protocol), planned=goal, completed=closed,
                templates=len(seen), complete=closed == goal, runtime_only=runtime_only,
                remaining=max(0,goal-len(block)), pending=len(block)-closed,
                next_slot=schedule[len(block)] if closed==len(block)<goal else None)


def check_model_inputs(rows, manifest, folder, runtime_only, *, require_complete=False):
    """Verify provenance without opening the weights, fitting a model or reading any test targets."""
    report = read(folder / "metrics.json")
    if (report["checkpoint_sha256"] != digest(folder / "model.pt") or
            report["version"] != manifest["version"] or report["split_id"] != manifest["split_id"] or
            report["runtime_only"] != runtime_only or report["labels"] != (
                ["runtime_s"] if runtime_only else ["runtime_s", "energy_j"]) or
            report["config"] != CFG["training"] or report["limits"] != CFG["cluster"] or
            report["pricing"] != CFG["tariff"] or report["seed"] != CFG["seed"]):
        raise Halt("Model provenance differs from the frozen study")
    prefix = "runtime-" if runtime_only else ""
    for split, phase in (("train", "training"), ("validation", "validation")):
        eligible = [r for r in rows if r["phase"] == prefix + phase and valid(r, not runtime_only)]
        ids = report[split + "_runs"]
        observed = [r["run_id"] for r in eligible]
        expected = sorted(name for name, w in manifest["workloads"].items() if w["split"] == split)
        if (len(ids) != report[split + "_rows"] or len(ids) != len(set(ids)) or ids != observed[:len(ids)]
                or report[split + "_templates"] != expected or
                sorted({r["template"] for r in eligible[:len(ids)]}) != expected or
                any(r["split"] != split or r["energy_required"] != (not runtime_only) for r in eligible[:len(ids)])):
            raise Halt("Training or validation labels do not belong to the declared split")
        if require_complete and ids != observed:
            raise Halt("The measured checkpoint predates the completed collection. Resume ./bd08 full.")
    if set(report["train_runs"]) & set(report["validation_runs"]):
        raise Halt("Validation leakage")
    return dict(checkpoint_sha256=report["checkpoint_sha256"], training=report["train_rows"],
                validation=report["validation_rows"], labels=report["labels"])


def check_fgcs(row, prior, by_id):
    """Every replay label must come from this session or disjoint allowed training templates."""
    detail = row["decision"]
    if row["attempt"] == 1:
        if row["config"] != CFG["reference"]:
            raise Halt("FGCS must pay for the first characterization")
        return
    folder = ROOT / detail["evidence"]
    inputs = read(folder / "inputs.json")
    if (inputs["seed"] != row["seed"] or read(folder / "suggestion.json")["controls"] != row["config"]
            or inputs["candidates"][-1] != detail["fgcs_candidates"]
            or row["config"] not in detail["fgcs_candidates"] or row["config"][-1]
            or inputs["revision"] != (ROOT / "evidence/m4/revision.txt").read_text().strip()):
        raise Halt("Mismatched FGCS proposal")
    expected = [r["run_id"] for r in prior if valid(r, row["energy_required"])]
    if [x["_id"] for x in inputs["observed"]] != expected or expected != detail["replayed"]:
        raise Halt("FGCS replay mixed sessions or skipped valid observations")
    phase = "training" if row["energy_required"] else "runtime-training"
    sources = [x["_id"] for x in inputs["source"]]
    if len(sources) != detail["source_count"] or len(set(sources)) != len(sources):
        raise Halt("Inconsistent FGCS history size")
    for uid in sources:
        example = by_id[uid]
        if (example["phase"] != phase or example["split"] != "train" or example["template"] == row["template"]
                or example["version"] != row["version"] or example["end_utc"] > row["decision_utc"]
                or not valid(example, row["energy_required"])):
            raise Halt("Disallowed FGCS source observation")
    for desc in inputs["source"] + inputs["observed"]:
        actual = by_id[desc["_id"]]
        env = desc["environment"]
        c = Config(env["executor_instances"], env["executor_cores"], env["executor_memory_gb"],
                   env["sql_shuffle_partitions"], env["sql_adaptive"])
        if (desc["app_benchmark_workload"] != actual["template"] or desc["time_execution"] != actual["runtime_s"]
                or list(c) != actual["config"] or c.a or len(desc["vector_metrics_garralda"]) != 100):
            raise Halt("FGCS descriptor does not match its real measurement")
