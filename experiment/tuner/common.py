import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
RESULTS = ROOT / "results"
CONFIG_PATH = ROOT / "config/study.json"
CFG = json.loads(CONFIG_PATH.read_text())
# The capacity check is limited to three predeclared training templates.
# Its inputs, plans, measurements and run index are separate from the main study.
CAPACITY = os.environ.get("BD08_CAPACITY_CHECK") == "1"
CAPACITY_JOBS = ("tpch-06", "tpch-03", "tpch-01")
if CAPACITY:
    RESULTS = RESULTS / "capacity"
    CFG = {**CFG, "study": "bd08-capacity-sf16",
           "inputs": {"tpch_scale": 16, "data_dir": "data/capacity-sf16"}}
CLUSTER = CFG["cluster"]
if CLUSTER["host"] != "127.0.0.1":
    raise ValueError("This laptop study is restricted to loopback")
MASTER = f"spark://127.0.0.1:{CLUSTER['port']}"
SPARK = ROOT / ".runtime/spark/bin"
DATA = ROOT / CFG["inputs"]["data_dir"]
PYTHON = ROOT / ".venv/bin/python"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False)


def key(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj, *, exclusive=False):
    """Same-directory publication, with optional no-clobber semantics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            if exclusive:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
