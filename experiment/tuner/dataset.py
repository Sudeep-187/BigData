"""Checked joins between observed runs, frozen inputs and pre-run graphs."""
from dataclasses import dataclass
from .common import CFG, RESULTS, ROOT, read, key
from .plan import read_plan
from .metrics import valid
from .resources import Config


@dataclass
class Example:
    template: str
    run_id: str
    config: Config
    log_bytes_input: float
    n_tables: int
    targets: tuple


def examples(rows, m, *, runtime_only=False):
    import math
    prefix = "runtime-" if runtime_only else ""
    dest = {prefix+"training": [], prefix+"validation": []}
    cache = {}
    seen = set()
    for r in rows:
        if r["phase"] not in dest or not valid(r, not runtime_only):
            continue
        name = r["template"]
        w = m["workloads"][name]
        expected = "train" if r["phase"] == prefix+"training" else "validation"
        if w["split"] != expected or r["split"] != expected or r["version"] != m["version"] or r["split_id"] != m["split_id"]:
            raise ValueError("Split or provenance mismatch")
        if not runtime_only and not r["energy_required"]:
            raise ValueError("Expected the measured protocol")
        if r["run_id"] in seen:
            raise ValueError("Duplicate observation")
        seen.add(r["run_id"])
        if name not in cache:
            cache[name] = read_plan(m,name)
        if cache[name][0]["graph_id"] != r["graph_id"]:
            raise ValueError("Unexpected pre-run graph")
        y = (r["runtime_s"],) if runtime_only else (r["runtime_s"],r["energy_j"])
        dest[r["phase"]].append(Example(name, r["run_id"], Config(*r["config"]),
                                        math.log1p(w["input_bytes"]), len(w["tables"]), y))
    return dest[prefix+"training"], dest[prefix+"validation"], {k:v[1] for k,v in cache.items()}


def check_coverage(train, validation, m):
    expected = {s:{k for k,w in m["workloads"].items() if w["split"]==s} for s in ("train","validation")}
    for name, examples_ in [("train",train),("validation",validation)]:
        got = {x.template for x in examples_}
        if got != expected[name]:
            raise ValueError(f"Missing or unexpected {name} templates: {got ^ expected[name]}")
    if {x.template for x in train} & {x.template for x in validation}:
        raise ValueError("Training and validation overlap")
