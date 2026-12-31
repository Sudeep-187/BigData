import subprocess
from .common import ROOT, CFG, SPARK, utc, CAPACITY
from .resources import spark_args, Config
from .cluster import ready
from .plan import directory, read_plan


def prepare_plans(verified=None):
    from benchmarks.generate import verify
    m = verify() if verified is None else verified
    if any(not (directory(m["version"], name)/"meta.json").exists() for name in m["workloads"]):
        ready(idle=True)
        log = ROOT / ("evidence/capacity" if CAPACITY else "evidence/m6") / (utc().replace(":", "-") + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [SPARK / "spark-submit", *spark_args(Config(*CFG["reference"])), ROOT / "scripts/plans.py"]
        print("Plan capture log", log, flush=True)
        with log.open("x") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=420)
    for name in m["workloads"]:
        meta, graph = read_plan(m, name)
        print(name, meta["graph_id"][:12], len(graph["nodes"]), "nodes,", len(graph["edges"]), "edges")
