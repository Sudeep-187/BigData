"""Local JSON storage for the research release. No MongoDB or remote SSH calls."""
from functools import lru_cache
from pathlib import Path
import os
import json
from bson import json_util

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "external/fgcs/resources/dataset/historical_dataset.json"


@lru_cache(maxsize=1)
def historical():
    return json_util.loads(DATASET.read_text())


def matches(row, key, rule):
    for item in key.split("."):
        row = row.get(item)
    if not isinstance(rule, dict):
        return row == rule
    if len(rule) != 1:
        raise ValueError(rule)
    op, rhs = next(iter(rule.items()))
    if op == "$in":
        return row in rhs
    if op == "$nin":
        return row not in rhs
    if op == "$eq":
        return row == rhs
    if op == "$ne":
        return row != rhs
    raise ValueError(rule)


class LocalHistory:
    def __init__(self, conn):
        self.collection = conn.collection

    def read(self, predicate):
        if self.collection != "historical_dataset":
            raise ValueError(self.collection)
        data = [r for r in historical() if all(matches(r, k, x) for k, x in predicate.items())]
        print("Local JSON", DATASET.name, predicate, "rows", len(data))
        return data

    def write(self, document):
        # Local adaptations may preserve upstream diagnostics alongside their run logs.
        with open(os.environ["FGCS_OUTPUT"], "a") as f:
            print(json.dumps(document), file=f)
        return 1
