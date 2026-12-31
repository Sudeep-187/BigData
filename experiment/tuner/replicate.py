"""Independent timing replication of published choices. Never enters the study ledger."""
import csv
import random
import time
import uuid

from .common import CFG, ROOT, RESULTS, SPARK, read, save, utc
from .events import audit
from .resources import Config, cost, host_state, spark_args
from .validation import verify_output

PUBLIC = ROOT.parent / "results/data"
FIXED = Config(1, 1, 1, 64, True)
SEEDS = (3101, 3102, 3103, 3104, 3105)


def table(name):
    with (PUBLIC / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def schedule(version):
    trials = {r["run_id"]: r for r in table("trials.csv") if r["phase"] == "test"}
    tests = read(ROOT / "config/splits.json")["test"]
    chosen = {}
    for s in table("comparisons.csv"):
        q, method = s["template"], s["method"]
        row = trials[s["balanced"]]
        c = Config(*(int(row[k]) for k in "ncmp"), row["a"] == "True")
        if (row["template"] != q or row["method"] != method or row["version"] != version
                or row["eligible_3d"] != "True" or c.rejection()):
            raise ValueError("Incompatible published choice")
        chosen[q, method] = c
    for block, seed in enumerate(SEEDS, 1):
        rng = random.Random(seed)
        order = rng.sample(tests, len(tests))
        for q in order:
            full = chosen[q, "full"]
            choices = {"default": chosen[q, "default"], "selected": full, "fixed": FIXED,
                       "fgcs_off": chosen[q, "fgcs"], "selected_off": full._replace(a=False)}
            if choices["default"] != Config(1, 4, 1, 200, True) or choices["fgcs_off"].a:
                raise ValueError("Unexpected default or FGCS setting")
            groups = {}
            for label, c in choices.items():
                groups.setdefault(c, []).append(label)
            for c in rng.sample(list(groups), len(groups)):
                yield dict(block=block, order_seed=seed, template=q, config=list(c),
                           roles=groups[c], version=version)


def measure(folder, decision, manifest):
    from .cluster import ready
    from .ledger import Halt
    from .runner import run_process
    from .thermal import wait_for_headroom
    c = Config(*decision["config"])
    wait_for_headroom(c.required_gib(), cooldown=CFG["limits"]["gap_s"])
    ready(idle=True)
    host = host_state()
    if c.rejection(host["available_gib"]) or host["disk_free_gib"] < CFG["cluster"]["disk_reserve_gib"]:
        raise Halt("Insufficient resources for independent replication")
    events = folder / "events"
    events.mkdir(parents=True, exist_ok=False)
    default = "default" in decision["roles"]
    spec = dict(decision, run_id=uuid.uuid4().hex, method="default" if default else "replication",
                host=host, start_utc=utc())
    save(folder / "decision.json", spec, exclusive=True)
    cmd = [str(SPARK / "spark-submit"), *spark_args(c, default), "--conf", "spark.eventLog.enabled=true",
           "--conf", "spark.eventLog.compress=false", "--conf", f"spark.eventLog.dir={events}",
           str(ROOT / "scripts/run_sql.py"), str(folder)]
    save(folder / "command.json", cmd, exclusive=True)
    with (folder / "driver.log").open("x") as log:
        start = time.monotonic()
        rc, timeout = run_process(cmd, log, CFG["limits"]["timeout_s"])
        sec = time.monotonic() - start
    result = dict(runtime_s=sec, cost_usd=cost(c, sec), energy_j=None, end_utc=utc(),
                  timeout=timeout, returncode=rc)
    save(folder / "timing.json", result, exclusive=True)
    if rc or timeout:
        raise Halt(f"Spark application failed. Inspect {folder}")
    result.update(audit(folder))
    result.update(verify_output(manifest, decision["template"], folder))
    if not result["output_ok"] or result["query_s"] > sec:
        raise Halt(f"Invalid replication. Inspect {folder}")
    save(folder / "outcome.json", result, exclusive=True)
    return result


def run():
    from benchmarks.generate import verify
    from .ledger import Halt, serial_lock
    from .runner import machine
    with serial_lock():
        m = verify()
        folder = RESULTS / "replication"
        jobs = list(schedule(m["version"]))
        protocol = dict(jobs=jobs, machine=machine(), spark=CFG["spark_version"], tariff=CFG["tariff"])
        path = folder / "protocol.json"
        if path.exists():
            if read(path) != protocol:
                raise Halt("Replication protocol or host changed")
        else:
            save(path, protocol, exclusive=True)
        for i, job in enumerate(jobs, 1):
            p = folder / f"{i:03}"
            if (p / "outcome.json").exists():
                prior = read(p / "decision.json")
                if any(prior[k] != v for k, v in job.items()) or not read(p / "outcome.json")["output_ok"]:
                    raise Halt(f"Inconsistent previous measurement {p}")
                continue
            if p.exists():
                raise Halt(f"Inspect and archive interrupted application before resuming: {p}")
            print(utc(), f"{i}/{len(jobs)}", job["template"], job["roles"], flush=True)
            record = measure(p, job, m)
            print(f"Verified {record['rows']} rows in {record['runtime_s']:.3f} s", flush=True)
