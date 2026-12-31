"""Local master/worker lifecycle. Only signal processes with our recorded identity."""
import os
import secrets
import signal
import socket
import subprocess
import time
import json
import urllib.request
from pathlib import Path
from .common import ROOT, WORK, CFG, CLUSTER as C, SPARK, MASTER, read, save, utc

STATE = WORK / "cluster.json"


def status():
    with urllib.request.urlopen(f"http://127.0.0.1:{C['master_ui']}/json/", timeout=2) as r:
        return json.load(r)


def alive(record):
    try:
        proc = Path("/proc") / str(record["pid"])
        return (proc.stat().st_uid == os.getuid() and proc.joinpath("stat").read_text().split()[21] == record["start"]
                and record["class"].encode() in proc.joinpath("cmdline").read_bytes())
    except OSError:
        return False


def ready(idle=False):
    state = read(STATE)
    if len(state) != 2 or not all(alive(p) for p in state):
        raise RuntimeError("No verified BD-08 cluster. Run ./bd08 cluster start")
    info = status()
    workers = [w for w in info["workers"] if w["state"] == "ALIVE"]
    if (len(workers) != 1 or workers[0]["cores"] != C["cores"] or
            workers[0]["memory"] != C["heap_gib"] * 1024 or info["url"] != MASTER):
        raise RuntimeError("Unexpected worker, master URL or capacity")
    if idle and (info["activeapps"] or workers[0]["coresused"] or workers[0]["memoryused"]):
        raise RuntimeError("Worker is busy. Wait for the preceding application to exit.")
    return info


def stop():
    if not STATE.exists():
        return
    jobs = read(STATE)
    if jobs and alive(jobs[0]):
        try:
            if status()["activeapps"]:
                raise RuntimeError("Refusing to stop an active cluster")
        except OSError:
            pass
    for record in reversed(jobs):
        if alive(record):
            os.kill(record["pid"], signal.SIGTERM)
            for _ in range(100):
                if not alive(record):
                    break
                time.sleep(.1)
            if alive(record):
                raise RuntimeError(f"Still running: {record['pid']}")
    STATE.unlink(missing_ok=True)


def start():
    if STATE.exists():
        if any(alive(p) for p in read(STATE)):
            return ready()
        STATE.unlink()
    for port in [C["port"], C["worker_port"], C["master_ui"], C["worker_ui"]]:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    for d in ("worker", "logs", "scratch", "conf"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    conf = WORK / "conf/spark-defaults.conf"
    conf.parent.chmod(0o700)
    conf.write_text(
        "spark.master.rest.enabled false\nspark.dynamicAllocation.enabled false\n"
        "spark.driver.bindAddress 127.0.0.1\nspark.driver.host 127.0.0.1\n"
        "spark.ui.enabled false\nspark.port.maxRetries 0\nspark.sql.session.timeZone UTC\n"
        "spark.authenticate true\nspark.authenticate.secret " + secrets.token_hex(32) + "\n"
    )
    conf.chmod(0o600)
    records = []
    for role, args in [
        ("master.Master", ["--port", C["port"], "--webui-port", C["master_ui"]]),
        ("worker.Worker", ["--port", C["worker_port"], "--webui-port", C["worker_ui"],
                           "--cores", C["cores"], "--memory", str(C["heap_gib"]) + "g",
                           "--work-dir", WORK / "worker", MASTER])]:
        cls = "org.apache.spark.deploy." + role
        log = WORK / "logs" / (role + ".log")
        with log.open("a") as log_file:
            print(utc(), role, file=log_file, flush=True)
            proc = subprocess.Popen([SPARK / "spark-class", cls, "--host", "127.0.0.1", *map(str, args)],
                                    start_new_session=True, stdout=log_file, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=ROOT)
        record = dict(pid=proc.pid, start=Path(f"/proc/{proc.pid}/stat").read_text().split()[21], **{"class": cls})
        records.append(record)
        save(STATE, records)
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"Startup failed. Inspect {log}")
            try:
                if len(records) == 1 and status()["url"] == MASTER:
                    break
                if len(records) == 2:
                    return ready()
            except (OSError, RuntimeError, KeyError):
                pass
            time.sleep(.2)
        else:
            raise RuntimeError(f"Startup timed out. Inspect {log}")


def smoke():
    evidence = ROOT / "evidence/m2" / utc().replace(":", "-")
    evidence.mkdir(parents=True)
    save(evidence / "worker.json", start())
    opts = ["--master", MASTER, "--deploy-mode", "client", "--executor-memory", "1g",
            "--executor-cores", "2", "--total-executor-cores", "2", "--driver-memory", "1g"]
    for name, cmd, data, mark in [
        ("versions", [SPARK / "spark-submit", "--version"], None, CFG["spark_version"]),
        ("shell", [SPARK / "spark-shell", *opts],
         'val answer = spark.range(1000).groupBy().sum("id").first().getLong(0)\n'
         'println("BD08_SHELL_RESULT=" + answer + " master=" + sc.master + " app=" + sc.applicationId)\n:quit\n',
         "BD08_SHELL_RESULT=499500 master=" + MASTER),
        ("python", [SPARK / "spark-submit", *opts, ROOT / "scripts/smoke.py"], None,
         "BD08_PYTHON_RESULT=499500 master=" + MASTER)]:
        print("Running", name, "→", evidence, flush=True)
        logfile = evidence / (name + ".log")
        with logfile.open("w") as f:
            result = subprocess.run(cmd, input=data, text=True, stdout=f, stderr=subprocess.STDOUT, timeout=150)
        if result.returncode or mark not in logfile.read_text():
            raise RuntimeError(f"Check failed. Inspect {logfile}")
    save(evidence / "completed.json", ready())
    print("PASS", evidence)
