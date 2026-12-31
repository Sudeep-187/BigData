"""One fresh Spark application. Only the submitted SQL action is executed."""
import json
import sys
import time
import urllib.request
from pathlib import Path
from pyspark.sql import SparkSession
from tuner.common import CLUSTER, MASTER, CFG, read, save, utc, DATA
from tuner.plan import add_tables
from tuner.resources import Config
from tuner.validation import archive


def allocate(sc, conf):
    expiry = time.monotonic() + 25
    while True:
        executor_list = sc._jsc.sc().statusStore().executorList(True)
        found = {}
        for i in range(executor_list.size()):
            exe = executor_list.apply(i)
            if exe.id() != "driver":
                found[exe.id()] = {"cores": exe.totalCores()}
        with urllib.request.urlopen(f"http://127.0.0.1:{CLUSTER['worker_ui']}/json/", timeout=2) as r:
            runners = [e for e in json.load(r)["executors"] if e["appid"] == sc.applicationId]
        for runner in runners:
            if str(runner["id"]) in found:
                found[str(runner["id"])]["memory_mib"] = runner["memory"]
        if len(found) >= conf.n and len(found) == len(runners) and all("memory_mib" in v for v in found.values()):
            return found
        if time.monotonic() > expiry:
            return found
        time.sleep(.15)


def main(folder):
    decision = read(folder / "decision.json")
    m = read(DATA / "manifest.json")
    name = decision["template"]
    c = Config(*decision["config"])
    if c.rejection() or decision["version"] != m["version"]:
        raise RuntimeError("Run specification mismatch")
    spark = SparkSession.builder.appName("BD08-" + decision["run_id"]).getOrCreate()
    try:
        sc = spark.sparkContext
        if sc.master != MASTER or sc.version != CFG["spark_version"] or sc.getConf().get("spark.dynamicAllocation.enabled") != "false":
            raise RuntimeError("Unexpected cluster, Spark version or dynamic allocation")
        sc.setLogLevel("WARN")
        def allocation(label):
            observed = allocate(sc, c)
            effective = dict(sc.getConf().getAll())
            settings = {k: effective.get(k) for k in ("spark.cores.max","spark.executor.cores","spark.executor.memory")}
            for k in ["spark.sql.shuffle.partitions", "spark.sql.adaptive.enabled"]:
                settings[k] = spark.conf.get(k)
            ok = (len(observed) == c.n and all(e["cores"] == c.c and e.get("memory_mib") == c.m * 1024 for e in observed.values())
                  and all(settings[k] == v or (decision["method"] == "default" and settings[k] is None) for k, v in c.settings().items()))
            result = dict(master=sc.master, version=sc.version, application=sc.applicationId, executors=observed, settings=settings,
                          valid=ok, time=utc(), dynamic_allocation=False)
            save(folder / f"{label}.json", result, exclusive=True)
            if not ok:
                raise RuntimeError(f"Resource mismatch: {result}")
            return result
        first = allocation("allocation")
        sc.setJobGroup(decision["run_id"], name, interruptOnCancel=True)
        start = time.monotonic()
        df = add_tables(spark, m, name)
        qe = df._jdf.queryExecution()
        (folder / "before.txt").write_text(qe.executedPlan().toString())
        planning_s = time.monotonic()-start
        action = time.monotonic()
        rows = df.collect()
        query_s = time.monotonic() - action
        (folder / "executed.txt").write_text(qe.executedPlan().toString())
        last = allocation("allocation_end")
        if last["executors"] != first["executors"]:
            raise RuntimeError("Executor replacement during the run")
        archive(folder / "rows.json.gz", rows)
        save(folder / "application.json", dict(application=sc.applicationId, planned_s=planning_s, query_s=query_s,
             rows=len(rows), job_ids=list(sc.statusTracker().getJobIdsForGroup(decision["run_id"]))), exclusive=True)
        print("BD08_COMPLETED", sc.applicationId, name, len(rows), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
