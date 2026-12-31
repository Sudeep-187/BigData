"""One submission, one immutable decision and one immutable outcome."""
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path
from .cluster import ready
from .common import CFG, ROOT, RESULTS, SPARK, CLUSTER as C, save, read, utc, digest, key
from .energy import Meter
from .events import audit
from .ledger import Halt
from .plan import read_plan
from .resources import Config, host_state, spark_args, cost
from .validation import verify_output


def source_version():
    return key({str(p.relative_to(ROOT)): digest(p) for folder in ("tuner","scripts","benchmarks","baselines/fgcs")
                for p in sorted((ROOT/folder).glob("*.py"))})


def machine():
    model = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name"))
    return dict(cpu=model, kernel=platform.release(), threads=os.cpu_count(),
                memory_kib=int(Path("/proc/meminfo").read_text().splitlines()[0].split()[1]),
                java=(ROOT / ".runtime/jdk17/release").read_text().split('JAVA_VERSION="')[1].split('"')[0])


def run_process(command, output, timeout):
    proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        return proc.wait(timeout=timeout), False
    except (subprocess.TimeoutExpired, KeyboardInterrupt, SystemExit) as exc:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=1.2)
        except subprocess.TimeoutExpired:
            pass
        except ProcessLookupError:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        if not isinstance(exc, subprocess.TimeoutExpired):
            raise
        return proc.returncode, True


def submit(store, sid, c, m, decision, *, required):
    spec, used, left, remaining = store.remaining(sid)
    name = spec["template"]
    w = m["workloads"][name]
    if w["split"] != spec["split"] or m["version"] != spec["version"]:
        raise Halt("Frozen dataset mismatch")
    if w["split"] == "test" and (spec["phase"] != "test" or not required):
        raise Halt("Unseen workloads require the registered evaluation protocol and energy")
    if spec["phase"] == "test" and w["split"] != "test":
        raise Halt("Only held-out templates may enter the test phase")
    if spec["method"] == "default" and c != Config(1,C["cores"],1,200,True):
        raise Halt("Wrong expected Spark defaults")
    plan = read_plan(m, name)[0]
    meter = Meter(required)
    ready(idle=True)
    host = host_state()
    from .thermal import package_c, package_throttle_ms, require_mains
    host["package_c"] = package_c()
    host["package_throttle_ms"] = package_throttle_ms()
    reason = c.rejection(host["available_gib"])
    if host["disk_free_gib"] < C["disk_reserve_gib"]:
        reason = "low disk space"
    if reason:
        store.reject(sid, c, reason)
        raise Halt(reason)
    info = dict(decision=decision, host=host, graph_id=plan["graph_id"], plan_time_s=plan["elapsed_s"],
                source_revision=source_version(), tariff=CFG["tariff"], spark=CFG["spark_version"],
                machine=machine(), input_bytes=w["input_bytes"], family=w["family"], scale=m["sources"][w["family"]]["scale"],
                split_id=m["split_id"], cluster=C, energy_required=required)
    try:
        require_mains()
        row = store.reserve(sid, c, info)
    except Halt as exc:
        store.reject(sid, c, str(exc))
        raise
    folder = RESULTS / "raw" / row["run_id"]
    events = folder / "events"
    events.mkdir(parents=True, exist_ok=False)
    command = [str(SPARK / "spark-submit"), *spark_args(c, spec["method"] == "default"),
               "--conf","spark.eventLog.enabled=true", "--conf", "spark.eventLog.compress=false",
               "--conf", "spark.eventLog.dir=" + str(events), str(ROOT/"scripts/run_sql.py"), str(folder)]
    save(folder / "decision.json", row, exclusive=True)
    save(folder / "command.json", command, exclusive=True)
    print(utc(), sid, row["attempt"], c, row["run_id"], flush=True)
    result = dict(start_utc=utc(), output_ok=False, violations=[], status="failed", reason=None)
    interrupted = None
    try:
        with (folder / "driver.log").open("x") as output:
            start = meter.start()
            try:
                code, timed = run_process(command, output, row["timeout_s"])
            finally:
                end, measurement = meter.finish()
                result.update(end_utc=utc(), runtime_s=(end - start) / 1e9, energy_j=measurement["energy_j"],
                              energy_error=measurement.get("error"), domain=measurement.get("domain"))
                save(folder / "energy.json", measurement, exclusive=True)
        result["returncode"] = code
        if timed:
            result.update(status="timeout", reason="Trial timeout")
            result["violations"].append("timeout")
        elif code:
            result["reason"] = f"spark-submit exit {code}"
            for filename in ("allocation.json","allocation_end.json"):
                if (folder / filename).exists() and not read(folder / filename)["valid"]:
                    result["violations"].append("allocation")
                    result["actual"] = read(folder / filename)
                    break
        else:
            try:
                result.update(audit(folder))
            except ValueError as exc:
                if "allocation" in str(exc).lower():
                    result["violations"].append("allocation")
                raise
            result.update(verify_output(m, name, folder))
            if not result["output_ok"]:
                result.update(status="incorrect",reason=result["output_issue"])
            elif result["energy_j"] is None and required:
                result.update(status="missing_energy",reason=result["energy_error"])
            else:
                result["status"] = "ok"
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            result["status"] = "aborted"
            interrupted = exc
    duration = result.get("runtime_s")
    result["cost_usd"] = row["reserved_usd"] if duration is None else cost(c,duration)
    if duration is not None and duration > spec["limits"]["deadline_s"]:
        result["violations"].append("deadline")
    if result["cost_usd"] > left:
        result["violations"].append("spend")
    if result["violations"] and result["status"] == "ok":
        result.update(status="unsafe", reason=",".join(result["violations"]))
    result["after"] = host_state()
    result["after"]["package_c"] = package_c()
    result["after"]["package_throttle_ms"] = package_throttle_ms()
    save(folder / "outcome.json", result, exclusive=True)
    store.finish(row["run_id"], result)
    print({k:result.get(k) for k in ["status","runtime_s","energy_j","cost_usd","rows","reason"]}, flush=True)
    if interrupted:
        raise interrupted
    return {**row, **result}
